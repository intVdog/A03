# 手机版回单检测相机

Android WebView 外壳 + 本地网页实现的检测相机。构建产物在项目根目录：

- `receipt_camera.apk`（应用名：回单检测相机，package：`com.qunikin.receiptcamera`）

## 功能

- 底部中间拍摄键：
  - 短按：拍摄当前画面并检测。
  - 长按：开启/停止实时检测（开启后即使松手也持续检测，再次长按停止）。
- 底部右侧：从系统相册选择图片并检测。
- 底部左侧：开关手电筒（取决于设备和 WebView 是否暴露 torch 能力）。
- 顶部悬浮状态条：灰色/绿色/黄色/红色自动切换，显示“实时检测中…”“检测通过”“字迹不完整”等。
- 顶部右侧设置：
  - 图像增强：自动 / 开启 / 关闭。
  - 是否显示检测框（签名框、签名栏、防伪码框）。
  - 是否核对信息（关闭时只执行到流程四；开启后调用 7861 信息查询服务）。
  - 服务器地址：只填主机/IP（例如 `192.168.1.100`），检测固定走 7860，信息查询固定走 7861。
- 实时检测通过后自动保存当前拍摄画面到相册 `Pictures/回单检测`；连续检测到相同信息不会重复保存（按单号或公司/客户/日期去重）。

## 服务端

项目根目录启动：

```bash
HOST=0.0.0.0 ./start.sh
```

会同时启动：

- `:7860` 主审核服务（检测接口 `/api/audit`）
- `:7861` 手机信息查询服务（`/api/mobile/verify`、`/api/mobile/info`、`/api/mobile/search`、`/api/mobile/meta`）

`/api/audit` 已支持手机端需要的参数：

- `info=0`：关闭服务端内部的流程五信息比对，但保留抬头 OCR/二维码字段。
- `names=0/1`：是否识别客户签名姓名。
- `order_no=0/1`：是否做抬头 OCR。

## 重新构建

当前环境已安装独立工具链到 `env/android-tools` 和 `env/android-sdk`。可直接运行：

```bash
./mobile_camera/build.sh
```

脚本会重新编译资源、Java、DEX、签名，输出到项目根目录 `receipt_camera.apk`。如果换机器，请把 `JAVA_HOME` 指向 JDK 17、`ANDROID_SDK_ROOT` 指向含 `platforms/android-34` 与 `build-tools/34.0.0` 的 SDK。

`debug.keystore` 用于本地签名；升级安装时请保留它，否则 Android 会视为不同签名的应用。

## 说明

- 相机预览和页面运行在 `https://appassets.androidplatform.net` 安全来源，接口通过 CORS 访问本机/局域网服务端。
- Android 10+ 保存图片使用 MediaStore，不需要额外存储权限；Android 8/9 会申请旧版存储权限，权限不足时退到应用目录。
- WebView 需要 Android System WebView 支持 `getUserMedia` 与 torch 约束；不同设备的手电筒支持情况可能略有差异。
