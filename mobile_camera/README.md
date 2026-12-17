# 物流回单检测

Android WebView 外壳 + 手机端本地推理的检测相机。构建产物在项目根目录：

- `receipt_camera.apk`（应用名：物流回单检测，package：`com.qunikin.receiptcamera`；当前约 42MB，含模型和 WASM 推理引擎）

APK 内含检测模型和推理引擎，流程一至流程四全部在手机端完成；只有流程五从服务端 `7861` 拉取物流记录，字段核对也在手机端完成。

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
  - 是否核对信息：关闭时只执行流程一至流程四；开启后调用 `7861` 拉取物流记录并在手机端比对。
  - 服务器地址：只填主机/IP（例如 `192.168.1.100`）；流程五查询固定走 `7861`，检测不再依赖服务端 `7860`。
- 实时检测通过后自动保存当前拍摄画面到相册 `Pictures/回单检测`；连续检测到相同信息不会重复保存（按单号或公司/客户/日期去重）。

## 手机端本地推理

推理使用 WebView 内的 ONNX Runtime Web（WASM）完成，模型和配置随 APK 打包：

- `models/signature_yolo_best.onnx`：签名检测（YOLO）。
- `models/quality_mobilenetv3s.onnx` + `models/quality_mobilenetv3s.json`：签名清晰度/完整性质量模型。
- `models/ch_PP-OCRv4_rec_infer.onnx` + `data/ppocr_keys.json`：客户签名姓名识别。
- `js/zxing_reader.wasm` + `js/zxing-reader.js`：防伪二维码识别。
- `data/pipeline.json`：签名栏模板、检测校准、质量阈值、决策权重、防伪密钥和签发登记表。
- `ort/ort.wasm.min.js` + `ort/ort-wasm-simd-threaded.wasm` + `ort/ort-wasm-simd-threaded.mjs`：ONNX Runtime Web。

本地处理流程：

1. 二维码解码，校验 HMAC 并查询内置签发登记表。
2. YOLO 签名检测，过滤二维码区域内的误检。
3. 使用内置签名栏模板校验客户签名位置。
4. 质量模型对签名 ROI 做清晰度和完整性分级。
5. 客户签名文字识别（PP-OCRv4，多个裁切比例取高置信结果）。
6. 抬起字段（公司、单号、日期）优先从已验签二维码读取；客户名只来自本地 OCR。
7. 流程五：`GET /api/mobile/info?order_no=` 拉取物流记录，在页面内比较公司/单号/时间/客户名。

限制说明：

- Qwen3-VL-Plus 是云端接口，未放进 APK；客户名识别使用 PP-OCRv4，并加入多裁切兜底。
- 服务端的 YOLO 低置信切片/提示框恢复没有移植；手机端使用整图 YOLO 推理。
- 签名栏位置使用随包模板和检测框/二维码几何匹配，没有完整移植服务端 OpenCV 版面分析。

## 服务端

手机端只需要启动信息查询服务；`7861` 只返回物流记录，不做识别核对。

```bash
source scripts/env.sh
python app/mobile_info.py --host 0.0.0.0 --port 7861
```

或者用根目录脚本同时启动桌面审核服务（`7860`）和手机信息查询服务（`7861`）：

```bash
HOST=0.0.0.0 ./start.sh
```

手机信息查询服务接口：

- `GET /api/mobile/info?order_no=...`：按单号返回一条物流记录。
- `GET /api/mobile/search?...`：按公司/客户/单号/地址/日期查询。
- `GET /api/mobile/meta`：公司和总条数信息。
- `POST` 已移除，服务端不做核对。

手机端字段核对逻辑：

- 单号不存在：`单号无效`。
- 无单号：`未识别到单号`。
- 任一字段不一致：`信息不匹配`。
- 任字段未识别：`部分信息无法比对`。
- 全部一致：检测结论通过。

## 重新构建

当前环境已安装独立工具链到 `env/android-tools` 和 `env/android-sdk`。可直接运行：

```bash
./mobile_camera/build.sh
```

脚本会重新编译资源、Java、DEX、签名，输出到项目根目录 `receipt_camera.apk`。如果换机器，请把 `JAVA_HOME` 指向 JDK 17、`ANDROID_SDK_ROOT` 指向含 `platforms/android-34` 与 `build-tools/34.0.0` 的 SDK。

`debug.keystore` 用于本地签名；升级安装时请保留它，否则 Android 会视为不同签名的应用。

第三方组件许可见 `THIRD_PARTY_NOTICES.md`；APK 内放在 `assets/mobile/licenses/`。

## 说明

- 相机预览和页面运行在 `https://appassets.androidplatform.net` 安全来源。
- Android 10+ 保存图片使用 MediaStore，不需要额外存储权限；Android 8/9 会申请旧版存储权限，权限不足时退到应用目录。
- WebView 需要 Android System WebView 支持 `getUserMedia`、WASM 和 torch 约束；不同设备的手电筒支持情况可能略有差异。
