package com.qunikin.receiptcamera;

import android.Manifest;
import android.app.Activity;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * 物流回单检测的 Android 外壳。
 *
 * 相机预览、取景、手势、本地模型推理都在 assets/mobile 中的页面里实现；这里只负责：
 *   - 以安全来源提供本地页面（https://appassets.androidplatform.net/mobile/...）
 *   - 申请相机权限并授予 WebView 摄像头访问
 *   - 处理系统图片选择器
 *   - 把手电筒/相册保存交给页面通过 AndroidBridge 调用（保存由原生完成）
 */
public class MainActivity extends Activity {
    private static final String APP_HOST = "appassets.androidplatform.net";
    private static final String START_URL = "https://" + APP_HOST + "/mobile/index.html";
    private static final boolean DEBUG_WEBVIEW = true;
    private static final int REQUEST_FILE = 1001;
    private static final int REQUEST_PERMISSIONS = 1002;

    private WebView webView;
    private ValueCallback<Uri[]> filePathCallback;
    private boolean pageLoaded = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        if (DEBUG_WEBVIEW) WebView.setWebContentsDebuggingEnabled(true);
        webView = new WebView(this);
        webView.setBackgroundColor(Color.BLACK);
        setContentView(webView);
        // Android 15 上 Window.getInsetsController() 需要 DecorView 已创建，
        // 必须放在 setContentView() 之后，否则启动即空指针。
        applyFullscreen();

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setAllowContentAccess(true);
        settings.setAllowFileAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        settings.setJavaScriptCanOpenWindowsAutomatically(false);

        webView.setWebViewClient(new LocalAssetClient());
        webView.setWebChromeClient(new CameraChromeClient());
        webView.addJavascriptInterface(new AndroidSaver(), "AndroidBridge");

        List<String> needed = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.CAMERA);
        }
        if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P
                && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.WRITE_EXTERNAL_STORAGE);
        }
        if (needed.isEmpty()) {
            loadPage();
        } else {
            requestPermissions(needed.toArray(new String[0]), REQUEST_PERMISSIONS);
        }
    }

    private void loadPage() {
        if (pageLoaded || webView == null) return;
        pageLoaded = true;
        webView.loadUrl(START_URL);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQUEST_PERMISSIONS) {
            // 即使相机权限被拒绝也加载页面，由页面显示明确提示，用户可去系统设置恢复。
            loadPage();
        }
    }

    private void applyFullscreen() {
        Window window = getWindow();
        window.setStatusBarColor(Color.BLACK);
        window.setNavigationBarColor(Color.BLACK);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false);
            try {
                WindowInsetsController controller = window.getInsetsController();
                if (controller != null) {
                    controller.hide(WindowInsets.Type.statusBars() | WindowInsets.Type.navigationBars());
                    controller.setSystemBarsBehavior(
                            WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
                }
            } catch (RuntimeException exc) {
                // 个别 Android 15/OEM 版本在窗口尚未附加时取不到 InsetsController；
                // 页面加载后的 onWindowFocusChanged 会再次尝试。
            }
        } else {
            View decor = window.getDecorView();
            decor.setSystemUiVisibility(
                    View.SYSTEM_UI_FLAG_FULLSCREEN
                            | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                            | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                            | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                            | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                            | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) applyFullscreen();
    }

    @Override
    public void onDestroy() {
        if (webView != null) {
            webView.stopLoading();
            webView.destroy();
            webView = null;
        }
        super.onDestroy();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQUEST_FILE) {
            Uri[] result = null;
            if (resultCode == RESULT_OK && data != null && data.getData() != null) {
                result = new Uri[] {data.getData()};
            }
            if (filePathCallback != null) {
                filePathCallback.onReceiveValue(result);
                filePathCallback = null;
            }
        }
    }

    private class LocalAssetClient extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri uri = request.getUrl();
            if (uri != null && APP_HOST.equals(uri.getHost())) {
                String path = uri.getPath();
                if (path == null || path.isEmpty() || "/".equals(path)) {
                    path = "/mobile/index.html";
                }
                String assetPath = path.startsWith("/") ? path.substring(1) : path;
                if (!assetPath.startsWith("mobile/")) {
                    assetPath = "mobile/" + assetPath;
                }
                try {
                    InputStream stream = getAssets().open(assetPath);
                    String mime = mimeType(assetPath);
                    String encoding = (mime.startsWith("text/") || mime.endsWith("javascript")
                            || mime.endsWith("json")) ? "utf-8" : null;
                    return new WebResourceResponse(mime, encoding, stream);
                } catch (IOException exc) {
                    byte[] body = "not found".getBytes(StandardCharsets.UTF_8);
                    return new WebResourceResponse("text/plain", "utf-8", 404,
                            "Not Found", null, new ByteArrayInputStream(body));
                }
            }
            return null;
        }

        private String mimeType(String path) {
            String lower = path.toLowerCase();
            if (lower.endsWith(".html") || lower.endsWith(".htm")) return "text/html";
            if (lower.endsWith(".css")) return "text/css";
            if (lower.endsWith(".js") || lower.endsWith(".mjs")) return "application/javascript";
            if (lower.endsWith(".json")) return "application/json";
            if (lower.endsWith(".wasm")) return "application/wasm";
            if (lower.endsWith(".onnx") || lower.endsWith(".bin")) return "application/octet-stream";
            if (lower.endsWith(".png")) return "image/png";
            if (lower.endsWith(".svg")) return "image/svg+xml";
            if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
            return "text/plain";
        }
    }

    private class CameraChromeClient extends WebChromeClient {
        @Override
        public void onPermissionRequest(final PermissionRequest request) {
            runOnUiThread(() -> {
                boolean cameraGranted = checkSelfPermission(Manifest.permission.CAMERA)
                        == PackageManager.PERMISSION_GRANTED;
                if (cameraGranted && Arrays.asList(request.getResources())
                        .contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    request.grant(new String[] {PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                } else {
                    request.deny();
                }
            });
        }

        @Override
        public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                         FileChooserParams params) {
            if (filePathCallback != null) {
                filePathCallback.onReceiveValue(null);
                filePathCallback = null;
            }
            filePathCallback = callback;
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("image/*");
            try {
                startActivityForResult(Intent.createChooser(intent, "选择图片"), REQUEST_FILE);
                return true;
            } catch (Exception exc) {
                filePathCallback = null;
                return false;
            }
        }
    }

    private class AndroidSaver {
        /**
         * 页面传 JPEG base64，原生写入系统相册。返回 "ok" 或 "error:原因"。
         * 保存到 MediaStore（Android 10+ 无需存储权限）。
         */
        @JavascriptInterface
        public String saveImage(String base64, String filename) {
            try {
                byte[] bytes = Base64.decode(String.valueOf(base64), Base64.DEFAULT);
                String name = sanitizeFilename(filename);
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    saveWithMediaStore(bytes, name);
                } else {
                    saveLegacy(bytes, name);
                }
                return "ok";
            } catch (Exception exc) {
                String message = exc.getMessage();
                if (message == null || message.isEmpty()) message = "保存失败";
                return "error:" + message;
            }
        }
    }

    private String sanitizeFilename(String filename) {
        String name = filename == null ? "receipt.jpg" : filename;
        name = name.replaceAll("[^A-Za-z0-9._-]", "");
        if (name.isEmpty()) name = "receipt";
        if (!name.toLowerCase().endsWith(".jpg")) name += ".jpg";
        return name;
    }

    private void saveWithMediaStore(byte[] bytes, String filename) throws IOException {
        ContentResolver resolver = getContentResolver();
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, filename);
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        values.put(MediaStore.Images.Media.RELATIVE_PATH,
                Environment.DIRECTORY_PICTURES + "/回单检测");
        values.put(MediaStore.Images.Media.IS_PENDING, 1);
        Uri uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri == null) throw new IOException("无法创建相册文件");
        try (OutputStream output = resolver.openOutputStream(uri)) {
            if (output == null) throw new IOException("无法打开相册文件");
            output.write(bytes);
        }
        values.clear();
        values.put(MediaStore.Images.Media.IS_PENDING, 0);
        resolver.update(uri, values, null, null);
    }

    private void saveLegacy(byte[] bytes, String filename) throws IOException {
        File dir;
        boolean publicDir = checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
        if (publicDir) {
            dir = new File(Environment.getExternalStoragePublicDirectory(
                    Environment.DIRECTORY_PICTURES), "回单检测");
        } else {
            dir = new File(getExternalFilesDir(Environment.DIRECTORY_PICTURES), "回单检测");
        }
        if (!dir.exists() && !dir.mkdirs()) throw new IOException("无法创建保存目录");
        File file = new File(dir, filename);
        try (FileOutputStream output = new FileOutputStream(file)) {
            output.write(bytes);
        }
        if (publicDir) {
            MediaScannerConnection.scanFile(this, new String[] {file.getAbsolutePath()},
                    new String[] {"image/jpeg"}, null);
        }
    }
}
