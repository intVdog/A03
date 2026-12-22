# 物流回单检测

Android WebView 外壳 + 手机端本地推理的检测相机。构建产物在项目 `dist` 目录：

- `dist/receipt_camera.apk`（应用名：物流回单检测，package：`com.qunikin.receiptcamera`；当前约 42MB，含模型和 WASM 推理引擎；2.0.8）

APK 内含检测模型和推理引擎，流程一至流程四正常情况下在手机端完成；YOLO 漏检或姓名识别失败时调用 Qwen3-VL-Plus 云端兜底。流程五从服务端 `7861` 拉取物流记录，字段核对仍在手机端完成。

## 真机预览

![新版二维码订单识别信息](screenshot.png)

![设置页](screenshot-settings.png)

## 功能

- 底部中间拍摄键：
  - 单击：拍摄当前画面并检测一次。
  - 按住：进入实时检测；松开即停止实时检测。
  - 实时检测中某轮失败会立即进入下一轮；通过后停顿约 600ms 再继续，并自动去重保存。
- 底部右侧：从系统相册选择图片并检测。
- 底部左侧：开关手电筒（取决于设备和 WebView 是否暴露 torch 能力）。
- 左上角对焦按钮 / 点击取景画面：触发一次对焦；启动时也会自动对焦。摄像头以 4K 取景，二维码用高分辨率帧单独解码。
- 左侧悬浮“识别信息”卡：显示公司、单号、日期、客户名、防伪码状态和核对状态；点击标题可折叠。
- 顶部悬浮状态条：灰色/绿色/黄色/红色自动切换，显示“实时检测中…”“检测通过”“未检测到防伪码”“字迹不完整”等。
- 顶部右侧设置：
  - 图像增强：开关（开=自动，关=关闭）。
  - 是否显示检测框（签名框、签名栏、防伪码框）。
  - 签名栏检测：关闭后跳过签名是否位于签收栏内的判定，并隐藏签名栏框；无有效防伪码时也会自动跳过。
  - 是否核对信息：关闭时只执行流程一至流程四；开启后调用 `7861` 拉取物流记录并在手机端比对。
  - 服务器地址：只填主机/IP（例如 `192.168.1.100`）；流程五查询固定走 `7861`，检测不再依赖服务端 `7860`。
  - 设置即时自动保存，无“保存”按钮；开关/服务器地址修改后立即生效，关闭设置页即返回。
- 实时检测通过后自动保存当前拍摄画面到相册 `Pictures/回单检测`；连续检测到相同信息不会重复保存（按单号或公司/客户/日期去重）。
- 多签版式按模板栏位做角色归属：左侧司机签名匹配司机栏后丢弃，只审核右侧客户签收栏；不会把司机签名当作客户签名。

## 手机端本地推理

推理使用 WebView 内的 ONNX Runtime Web（WASM）完成，模型和配置随 APK 打包：

- `models/signature_yolo_best.onnx`：签名检测（YOLO）。
- `models/quality_mobilenetv3s.onnx` + `models/quality_mobilenetv3s.json`：签名清晰度/完整性质量模型。
- `models/ch_PP-OCRv4_rec_infer.onnx` + `data/ppocr_keys.json`：客户签名姓名识别。
- `js/zxing_reader.wasm` + `js/zxing-reader.js`：防伪二维码识别。
- `data/pipeline.json`：签名栏模板、检测校准、质量阈值、决策权重和防伪密钥。
- `data/qwen.json`：Qwen3-VL-Plus 调用配置，含 API Key，不提交到 git；模板为 `mobile_camera/qwen.example.json`。未提供时自动跳过 Qwen 兜底。
- `ort/ort.wasm.min.js` + `ort/ort-wasm-simd-threaded.wasm` + `ort/ort-wasm-simd-threaded.mjs`：ONNX Runtime Web。

本地处理流程：

1. 二维码解码：相机画面另取 3000px 高分辨率帧解码，校验 HMAC 和单号格式（`YD` + 8 位日期数字 + 不少于 3 位序号，例如 `YD20261221003`）；APK 不内置签发登记表，也不在防伪阶段判断单号是否存在。低分辨率图在 1080p 下二维码像素不足时会失败。
2. YOLO 签名检测，过滤二维码区域内的误检。
3. YOLO 漏检时，APK 调用 Qwen3-VL-Plus 返回客户/司机签名框、姓名和抬头字段；返回的签名框继续进入模板/角色/位置/质量流程，可避免司机签名被当成客户。
4. 使用内置签名栏模板及二维码四角单应校验客户签名位置；可用设置关闭或自动跳过。
5. 质量模型对签名 ROI 做清晰度和完整性分级。
6. 客户签名姓名识别：PP-OCRv4 为主（多个裁切比例取高置信结果）；YOLO 有框但 PP-OCR 姓名为空时，回退 Qwen3-VL-Plus。
7. 抬头字段（公司、单号、日期）优先从已验签二维码读取；旧 SR2/SR1 码缺失时可回退 Qwen 结果。若旧版二维码没有写公司且已开启“核对信息”，公司一栏可用核对记录中的公司兜底显示。
8. 流程五（信息核对）：仅在此步骤通过 `GET /api/mobile/info?order_no=` 连接 `7861` 查询物流记录，并在页面内比较公司/单号/时间/客户名；单号是否存在也只在这里判断。
9. 检测结果同步更新左侧“识别信息”卡；未识别字段显示“—”。

限制说明：

- Qwen3-VL-Plus 作为 YOLO 漏检和姓名识别失败时的兜底，调用参数从 `data/qwen.json` 读取并随 APK 打包，调用 DashScope 接口需要联网。该配置文件已加入 `.gitignore`，不会进入代码仓库，但仍存在从 APK 提取的风险；正式发布建议改由服务端代理。Qwen 失败或未配置时继续使用本地 YOLO/PP-OCR 结果。
- 服务端的 YOLO 低置信切片/提示框恢复没有移植；手机端使用整图 YOLO 推理。
- 签名栏位置使用随包模板和检测框/二维码几何匹配，没有完整移植服务端 OpenCV 版面分析；模板或二维码不可用时可关闭“签名栏检测”。
- 4K 取景和高分辨率二维码帧依赖设备和 WebView 支持；不支持时会回退到 1080p，极小的屏幕二维码仍可能无法解码。
- 手机端防伪只验 HMAC 与单号格式，不查签发登记表。新订单不再需要同步内置名单或重编 APK；单号、公司、日期、客户等信息是否与物流库一致，由“核对信息”开启后的服务端查询结果决定。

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

- 单号不存在：`单号不存在`。
- 无单号：`未识别到单号`。
- 任一字段不一致：`信息不匹配`。
- 任字段未识别：`部分信息无法比对`。
- 全部一致：核对显示 `通过`（状态条仍显示 `检测通过`）。

核对状态在识别信息卡上显示为 `核对 通过`、`核对 信息不匹配`、`核对 单号不存在` 等；未开启“核对信息”时显示 `核对 未启用`。单号格式错误会在防伪阶段直接显示 `单号格式不正确`，不会发起服务端查询。

## 重新构建

构建前确认 Qwen 调用配置存在。首次使用可从模板复制并填写 API Key；不配置时 APK 仍可构建，只是不启用 Qwen 兜底：

```bash
cp mobile_camera/qwen.example.json mobile_camera/assets/mobile/data/qwen.json
```

当前环境已安装独立工具链到 `env/android-tools` 和 `env/android-sdk`。可直接运行：

```bash
./mobile_camera/build.sh
```

脚本会重新编译资源、Java、DEX、签名，输出到项目 `dist/receipt_camera.apk`。如果换机器，请把 `JAVA_HOME` 指向 JDK 17、`ANDROID_SDK_ROOT` 指向含 `platforms/android-34` 与 `build-tools/34.0.0` 的 SDK。

`debug.keystore` 用于本地签名；升级安装时请保留它，否则 Android 会视为不同签名的应用。

第三方组件许可见 `THIRD_PARTY_NOTICES.md`；APK 内放在 `assets/mobile/licenses/`。

## 说明

- 相机预览和页面运行在 `https://appassets.androidplatform.net` 安全来源。
- Android 10+ 保存图片使用 MediaStore，不需要额外存储权限；Android 8/9 会申请旧版存储权限，权限不足时退到应用目录。
- WebView 需要 Android System WebView 支持 `getUserMedia`、WASM 和 torch 约束；不同设备的手电筒支持情况可能略有差异。
