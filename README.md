# 物流回单智能签名审核系统

级联架构的签名审核系统：**检测 → 位置 → 质量 → 决策**，每一层可独立验证、独立替换。
面向物流回单场景，解决"有没有签名 / 签名在哪 / 签得好不好"三个递进问题。

> **当前审核范围**：只审核客户签收和防伪码；司机签字不参与检测结果、必填判定、姓名识别、
> 界面展示和物流库比对（`active_roles: [customer]`）。

> **Web 审核门禁**：单张审核和批量任务会先查询物流库中的单号是否有效；单号无效时直接短路，
> 不执行阶段1~3的签名检测、位置校验和质量分级；界面后续步骤仍列出但全部显示“跳过”。

```
回单原图
  → 阶段1  SAHI 切片 + YOLO 签名检测         → 签名框 + 置信度
  → 阶段2  签名栏 ROI 位置校验（版面规则）    → 位置通过 / 位置异常
  → 阶段3  ROI 质量分级（传统指标 + MobileNetV3-Small 融合） → 清晰度 + 完整性（含置信度）
  → 决策层 位置 ∧ 清晰度 ∧ 完整性              → 合格 / 不合格原因 / 转人工
```

级联的意义：检测模型可以换（YOLOv8n ↔ YOLOv8s ↔ 微调版 ↔ ONNX），质量分类器可以换
（规则 ↔ MobileNetV3），位置规则可以换（预定义区域 ↔ 版面分析 ↔ 关闭），三者互不阻塞。

---

## 手机端（Android 本机推理）

`mobile_camera/` 提供 Android 版「物流回单检测」APK（当前 2.0.7）。流程一至流程四在手机端本地完成（二维码防伪、YOLO 签名检测、模板位置校验、质量模型、客户名 OCR）；YOLO 漏检或姓名识别失败时调用 Qwen3-VL-Plus 兜底，流程五从 `7861` 拉取物流记录并在手机端比对。拍摄键单击检测一次、按住实时检测、松开停止；支持 4K 取景与高分辨率二维码帧、悬浮“识别信息”卡、左上角重新对焦、即时自动保存的设置页、可关闭的“签名栏检测”，以及 YOLO 漏检时由 APK 内嵌逻辑调用 Qwen3-VL-Plus 返回签名框/姓名（需联网）。

```bash
# 仅启动手机信息查询服务（只返回物流记录，不做核对）
source scripts/env.sh
python app/mobile_info.py --host 0.0.0.0 --port 7861

# 或同时启动桌面 7860 与手机 7861
HOST=0.0.0.0 ./start.sh
```

构建 APK：

```bash
./mobile_camera/build.sh
```

详细说明见 [mobile_camera/README.md](mobile_camera/README.md)。

---

## 1. 快速开始

```bash
# 1) 激活环境（首次会自动检查依赖）
source scripts/env.sh

# 1b) 默认物流库为 MySQL：启动项目内 MySQL（首次初始化后常驻）
./scripts/mysql_start.sh

# 2) 单张审核（默认开启防伪码校验，无有效码 -> 不合格）
python scripts/run_audit.py --input 回单.jpg
# 只测检测/位置/质量时临时关闭防伪码
python scripts/run_audit.py --input data/synthetic/images/syn_00001.jpg --no-provenance

# 3) 批量审核（输出 CSV + 标注图 + 汇总；QA 演示用 --no-provenance）
python scripts/run_audit.py --input data/synthetic/images --limit 100 --out outputs/batch --no-provenance

# 3b) 多页 PDF / 多进程（扫描仪、高拍仪导出的 PDF 按页拆分）
python scripts/run_audit.py --input 回单扫描.pdf --workers 4 --out outputs/batch

# 4) 一键启动统一前端（上传审核 + 实时检测同页）与手机信息查询服务（7860 + 7861；默认验防伪码）
./start.sh                           # 打开 http://127.0.0.1:7860，用 admin / 123456 登录
# 也可以手工启动 7860 主服务（手机 7861 需另起 app/mobile_info.py；可通过 --port 改端口）
python app/webapp.py --port 7860

# 5) ONNX 部署（先导出，再用 ONNX 配置跑）
python tools/export_onnx.py
python scripts/run_audit.py --input 回单.jpg --config configs/deploy_onnx.yaml
```

环境说明：本机原本没有 conda，且 `$HOME` 在沙箱内只读，因此 conda 根前缀被重定向到
`env/mamba`（micromamba 管理，环境名 `sigaudit`）。`scripts/env.sh` 已封装全部路径，
`source` 一次即可，无需手工激活。多页 PDF 支持依赖系统 poppler-utils 的 `pdftoppm`
（当前环境已安装；缺失时 PDF 入口会给出明确提示）。

> 仓库说明：`env/` 与 `data/raw/` 不提交到 Git（分别用 `scripts/setup_env.sh` 和
> `tools/fetch_datasets.py` 重建/下载）；构建好的训练/评测数据在 `data/`，权重在
> `weights/`。`outputs/` 只保留打印测试单（`outputs/print/`）、顶层指标 JSON 和训练元数据，
> 其余大体积生成物请在本地重跑生成。

---

## 2. 目录结构

```
start.sh                # 一键启动 7860 主服务 + 7861 手机信息查询服务
configs/
  default.yaml          # 四层参数（检测/位置/质量/决策）
  templates.yaml        # 签名栏模板库（归一化坐标）
src/sigaudit/
  detector.py           # 阶段1：YOLO + SAHI 切片（自实现 NMS 合并 / 可选 sahi 库后端）
  position.py           # 阶段2：模板规则 + 版面分析（霍夫直线 + 形态学单元格）
  quality.py            # 阶段3：传统指标（拉普拉斯方差/填充率/连通域/笔画宽度）
  classifier.py         # 阶段3：MobileNetV3-Small + 手工特征融合，双分类头
  decision.py           # 决策层：双阈值三分判决（合格/不合格/转人工）
  provenance.py         # 防伪来源校验（带签名的二维码，HMAC）
  calibration.py        # 检测置信度校准（Platt scaling），原始分保留
  capture.py            # 采集预处理：纸张边缘/透视/反光/阴影/模糊、坐标映射
  consensus.py          # 同一回单 2~4 帧的一致性投票
  pdf.py                # 多页 PDF 按页栅格化（pdftoppm）
  llm.py                # 可选：转人工样本交给大模型复核（OpenAI 兼容接口）
  pipeline.py           # 级联编排，逐层计时、逐层可替换
  logistics.py          # 物流库读写、地址补齐、自动单号、查询
  info_match.py         # 识别字段与物流库比对
  multisign.py          # 多签模板与角色过滤
  ocr.py order_no.py sign_text.py qwen_ocr.py  # 抬头/单号/姓名识别与云端兜底
  receipt_generator.py  # 防伪回单 PDF 生成
  enhance.py            # 低光/低对比/过曝增强
  config.py schema.py utils.py
tools/
  fetch_datasets.py     # 下载开源签名数据集（HF 镜像，带 429 退避）
  fix_lfs.py            # 修复 git clone 得到的 LFS 指针文件
  gen_synthetic_receipts.py  # 合成回单：表格/红章/签名栏 + 质量标签
  gen_handwriting_receipts.py  # 中英文手写签名回单（训练/评测，带质量与位置标签）
  gen_cn_signature_set.py    # 纯中文楷体签名评测集（80 张）
  eval_handwriting.py        # 中英文手写评测：按文种拆分 检测/位置/质量/端到端
  prepare_dataset.py    # 汇总为 YOLO 检测数据集
  train_detector.py     # 阶段1 微调（yolov8n/s，CPU 可跑）
  build_quality_dataset.py   # ROI 裁剪 + 传统指标预标注
  train_quality.py      # 阶段3 训练（冻结骨干 → 全量微调）
  calibrate_thresholds.py    # 双阈值标定 + 规则阈值分位标定
  evaluate.py           # 检测层 mAP / 端到端审核准确率
  eval_position.py      # 阶段2 独立验证（真值框隔离检测噪声）
  import_logistics_db.py  # 汇总本地/MySQL 物流库
  make_print_pair.py  # 生成带码/无码打印测试对
  issue_receipt.py      # 签发：贴带签名防伪二维码 + 写登记表
  verify_provenance.py  # 批量验防伪码（解二维码 -> 验签 -> 查登记表）
  provenance_demo.py    # 防伪演示：签发真回单 + 四类伪造 + 端到端判决
  benchmark.py          # 逐层耗时 + SAHI 开关对照
  analyze_detector_by_source.py  # 按来源（合成/公开/手写）拆分检测表现
  eval_cn_signature.py   # 中文签名域外对照实验
  fit_calibration.py     # 在检测验证集上拟合置信度校准（Platt）
  regression_check.py    # 权重/阈值升级后的重校准 + 回归检查
  export_onnx.py         # 导出部署用 ONNX（检测 + 质量）及校验
  export_annotation.py   # 导出 Label Studio JSON / LabelImg VOC
  import_labelstudio.py  # Label Studio 结果转回 YOLO 标签
  acceptance_report.py   # 需求指标汇总（输出 outputs/acceptance.json）
scripts/
  setup_env.sh          # 从零重建环境（micromamba）
  env.sh                # 环境激活（source 一次）
  run_audit.py          # 批量审核 CLI
  camera_audit.py       # 实时摄像头：USB / 手机 IP Webcam / RTSP / 视频文件
app/webapp.py           # 标准库 HTTP 服务（静态资源 + 登录会话 + 审核/批处理/物流 API）
app/mobile_info.py      # 手机端 7861 只读信息查询服务（只返回物流记录，不做核对）
app/static/             # 前端：login.* / auth-widget.js / index.html / style.css / app.js / queue.js / generator.* / logistics.*
src/sigaudit/auth.py    # MySQL 账号、PBKDF2 口令散列、登录会话
mobile_camera/          # Android 本机推理工程、模型/ORT 资源和 APK 构建脚本
docs/                   # 文档与当前界面预览图（ui-*.png）
environment.yml         # conda 环境定义
weights/                # 权重（检测 + 质量分类器）
data/                   # 数据集（raw / synthetic / detection / quality）
outputs/                # 评测结果 JSON / 打印测试单；大体积训练/批量结果本地生成
```

---

## 3. 数据

| 来源 | 内容 | 用途 |
| --- | --- | --- |
| `Ultralytics/Signature` | 100 训练 / 35 验证，视频帧签名 | 检测 |
| `LibreYOLO/signatures-xc8up` | 257 / 74 / 37，文档扫描签名 | 检测 |
| 合成回单（本项目生成） | 1000 张，含表格线、红章、签名栏 | 检测 + 质量分级 + 位置 |
| 合成中文签名回单（`data/cn_signature`） | 80 张，楷体中文姓名 | 纯中文评测集 |
| 中英文手写签名回单（`data/handwriting`） | 800 张（中文 420 / 英文 289 / 无签名 91） | 检测 + 质量 + 位置 |
| 中英文手写签名评测集（`data/handwriting_eval`） | 200 张（中文 99 / 英文 78 / 无签名 23） | 仅评测 |

合成回单刻意复现真实痛点：**红章与签名重叠**、细笔画、模糊、笔画断裂、签名签错位置。
它同时输出三类真值标签（`data/synthetic/meta.jsonl`）：

- `clarity`: `clear` / `blur`
- `completeness`: `complete` / `broken`
- `position`: `in_slot` / `out_slot`
- 以及 `has_signature`（含 164 张**无签名负样本**，避免模型学到"每张图都有签名"的偏置）

质量数据集另外用传统指标对公开签名数据做**预标注**，只保留高置信样本（264 个 ROI），
即方案中"传统指标用于预标注而非最终判决"的落地。

---

## 4. 各层实现要点

### 阶段0 防伪码校验（默认开启，`provenance.py`）

默认先解码防伪二维码、验 HMAC 签名、查签发登记表；**无有效码一律判不合格**（"来源不可信"）。
识别到二维码后还会过滤二维码区域内的误检签名（二维码纹理容易被当成签名），避免二维码
被误判为签名。调试或质量评测时可加 `--no-provenance` 关闭。详见第 9 节。

### 阶段1 签名检测（`detector.py`）

- **SAHI 切片**：512×512、重叠 35%，切片推理后把框映射回原图做类无关 NMS 合并。
  **默认 `auto`**：只有最长边 ≥6000px 才启用（依据见 8.1 的 A/B 实测）。
  自实现一份（`make_tiles` + `nms_boxes`），避免强依赖 sahi 版本细节；
  安装 sahi 后可将 `detector.backend` 切到 `sahi` 做交叉验证。
- **低置信度兜底**：整图已有候选框且分数 < 0.5 时补一次 512 切片推理，分数取切片、
  框几何取两次并集（切片框常只框住一条横画）；避免空白单据被切片误检。
- **低置信增强**：原始分数 < `enhance_below`（默认 0.75）时再试灰度图 / BGR 最大通道，
  只有与原最佳框重叠且分数更高的候选才替换（真实手写拍照更稳；见 8.9）。
- **图像增强（检测前）**：`enhance.mode: auto` 时先判断亮度/对比度，偏暗或“偏暗+低对比”才执行
  **gamma 校正 → CLAHE → 降噪 → 锐化**；过曝/高光溢出另走压暗+CLAHE 分支。全部只作用于 LAB
  的亮度通道，不改尺寸与几何，检测框坐标可直接沿用；正常光照（含白底回单）原图直通。
  增强只在流水线入口做一次，检测/位置/质量共用同一张图；实时预检与摄像头帧也共用该增强器，
  当前页面实时模式固定 `auto`，接口支持 `enhance=auto/always/off`。阈值与强度见
  `configs/default.yaml` 的 `enhance` 节；`tools/bench_lowlight.py`、`tools/bench_overexposure.py`
  复现 A/B 对比。
- **置信度校准**：`detector.calibration` 指向 Platt 参数文件；报告/决策使用校准后概率，
  原始 YOLO 分数保存在 `raw_score`。阈值仍按原始分数配置，流水线自动映射（见 8.9）。
- **检测器可替换**：任何 ultralytics 权重或导出的 ONNX 都直接可用；换权重后重跑校准。
- `use_sahi: true / false / auto` 三态，`false` 退化为整图推理，`true` 强制切片，用于 A/B 对照。

### 阶段2 位置校验（`position.py`）

三种可选方式：

1. **模板规则**（首选，零训练、确定性最高）：`configs/templates.yaml` 定义签名栏归一化
   坐标，检测框中心落入任一 slot 即通过；slot 会按 `margin` 外扩（宽松画框降低误判）。
2. **版面分析**（模板不固定时）：自适应二值化 → 水平/垂直形态学开运算修补断线 →
   霍夫直线 → 连通域得到候选单元格 → 按尺寸/长宽比/版面先验（偏下偏右）排序取前 K 个。
   准确率不需要 100%，只提供空间约束信号。

3. **模板自动选择**（`position.template: auto`）：把版面分析的候选单元格与模板库逐个比
   IoU，≥0.9 才采用对应模板，否则回退 `default`。新版 A4 打印回单的客户签收栏模板是
   `print_a4`（[0.379, 0.781, 0.710, 0.895]），双签版 `print_a4_dual` 的客户/司机栏位
   用于版面识别和角色过滤；旧合成版式仍用 `standard_bottom` / `wide_table` / `compact`。
   Web 工具栏也有模板下拉，可手动指定。

任一不可用（未配置模板 / 版面分析失败）时降级为 `skipped`，即"不做位置校验，只输出
检测和质量结果"，不会阻塞后续流程。

### 阶段3 质量分级（`quality.py` + `classifier.py`）

- **传统指标**：拉普拉斯方差、笔画填充率、最大连通域占比、碎连通域数、平均笔画宽度。
  所有 ROI 先缩放到固定高度 128 再计算 —— 拉普拉斯方差的绝对值受分辨率影响极大，
  这一步保证跨样本可比。
- **融合分类器**：MobileNetV3-Small 骨干（576 维）+ 5 维手工指标 → concat → FC →
  **共享骨干的两个分类头**（清晰度 / 完整性）。一次前向同时给两路判断。
- 拆成两个二分类而非"合格/不合格"四分类：类别边界模糊会导致标注一致性崩溃。
- `RuleGrader` 与 `MobileNetGrader` 同接口，可随时互切（`quality.mode`）。
- **客户签收栏特写质量 TTA**：实时特写对同一签名框按 `quality.closeup_pad_ratios`（默认
  `[0.05, 0.10, 0.20]`）做多 ROI 裁切，平均清晰度/完整性概率后再进双阈值。特写框常常
  刚好卡住笔画，单次裁切稍宽/稍窄就会翻转边界；多比例平均不靠放宽阈值，因此不会把模糊
  签名直接放成清晰。

### 决策层（`decision.py`）

- 判决与原因分离：不通过时返回原因码（`no_signature` / `position` / `blur` / `broken` / ...）。
- **多类别输出**：`category` = 无签名 / 合格 / 不合格 / 待人工，`category_detail` 给细分原因；
  `has_signature` 单独表示"有签名 / 无签名"。
- **双阈值三分判决**：`probs >= hi` 判通过，`<= lo` 判不通过，中间区间转人工。
- 阈值由 `tools/calibrate_thresholds.py` 按目标召回反解，可按业务风险调整。

---

## 5. 训练与标定流程

```bash
source scripts/env.sh

# 数据
python tools/fetch_datasets.py                 # 下载公开数据
python tools/fix_lfs.py --root data/raw/libreyolo_signatures \
                       --repo datasets/LibreYOLO/signatures-xc8up
python tools/gen_synthetic_receipts.py --n 1000
python tools/prepare_dataset.py                # -> data/detection（data.yaml）

# 阶段1
python tools/train_detector.py --model weights/yolov8n.pt \
       --epochs 14 --imgsz 512 --batch 16 --lr0 0.01

# 阶段3
python tools/build_quality_dataset.py          # -> data/quality（labels.csv + rois）
python tools/train_quality.py --epochs 30
python tools/calibrate_thresholds.py --write-ckpt --write-config

# 评测
python tools/evaluate.py detect --weights weights/signature_yolo_v2.pt
python tools/evaluate.py audit  --config configs/default.yaml
```

训练完成后把最优权重放到 `weights/signature_yolo_best.pt`，再执行
`python tools/export_onnx.py` 生成默认配置使用的 `weights/signature_yolo_best.onnx`
（640 输入，直接 onnxruntime 推理）。默认质量分类器仍使用 `weights/quality_mobilenetv3s.pt`。

---

## 6. 可替换性速查

| 想换的东西 | 怎么改 |
| --- | --- |
| 检测权重 | `configs/default.yaml: detector.weights` 或 `run_audit.py --weights ...` |
| SAHI 模式 | `detector.use_sahi: auto / true / false`，或 `--no-sahi`；切片尺寸走 `slice_wh` |
| 切片尺寸/重叠 | `detector.slice_wh` / `detector.overlap` |
| 位置规则 | `position.method: template / layout / none`，或 `--position` |
| 新增回单模板 | 往 `configs/templates.yaml` 里加一组归一化 slot |
| 版式自动识别 | `position.template: auto`（默认）；已知版式时直接写模板名（如 `print_a4`） |
| 质量评分器 | `quality.mode: auto / rule / mobilenet`，或 `--grader` |
| 特写质量 TTA | `quality.closeup_pad_ratios: [0.05, 0.10, 0.20]`（实时特写使用；批量仍用 `pad_ratio`） |
| 双阈值 | 跑 `calibrate_thresholds.py`，或改权重里的 `thresholds` |
| 收紧/放宽审核 | `decision.*`（`position_fail_is_manual`、`manual_below_score`、`weights`） |
| 防伪码校验 | 默认开启；`--no-provenance` 关闭；`provenance.enabled` / `decision.require_provenance` / `registry`；见第 9 节 |
| 模型格式 | 检测默认 ONNX 640、质量默认 PyTorch；`configs/deploy_onnx.yaml` 提供检测 + 质量全 ONNX；改 `detector.weights` 可切回 `.pt` |
| 大模型复核 | `llm.enabled: true` + `llm.base_url` / `llm.model`（OpenAI 兼容接口，默认关闭） |
| 多类别输出 | 结果里的 `category`（无签名/合格/不合格/待人工）与 `category_detail`；`has_signature` 表示有/无签名 |
| 标注工具 | `tools/export_annotation.py`（Label Studio JSON + VOC）、`tools/import_labelstudio.py` |
| 验收指标 | `python tools/acceptance_report.py` |

---

## 7. 前端界面

浏览器打开 `http://127.0.0.1:7860`（推荐执行 `./start.sh`）。首次访问会跳转到 `/login`，
默认管理员账号 `admin`、密码 `123456`，登录页可注册新账号。账号和 PBKDF2 口令散列保存在
MySQL 的 `app_users` 表，会话保存在 `app_sessions` 表；除 `/login`、`/register`、静态资源和
`/api/health` 外，页面与 API 均要求登录。单页应用，原生 HTML/CSS/JS，无构建步骤、无 CDN 依赖。
顶栏提供：

- **账号**：登录后显示当前用户名（管理员显示“管理员”），可点击“退出”结束会话。
- **实时检测**：在当前查看器内切换实时摄像头检测；
- **查询物流信息**：打开 `/logistics`；
- **新建物流订单**：打开 `/generator`；
- **主题按钮**：切换亮/暗主题。

`/camera` 现在只作为兼容旧链接，仍返回同一主页面，不会自动开启摄像头。旧独立摄像头页面（`camera.html` / `camera.js`）和失效的浏览器冒烟脚本已移除；本机 USB / IP Webcam / RTSP 采集仍使用 `scripts/camera_audit.py`。

![登录 / 注册](docs/ui-login.png)

![亮色主题](docs/ui-light.png)

![暗色主题](docs/ui-dark.png)

**功能**

- **亮/暗双主题**：顶栏按钮或快捷键 `T` 切换，首次跟随系统 `prefers-color-scheme`，
  选择写入 `localStorage`；`?theme=light|dark` 可强制指定。所有颜色走 CSS 变量，切换有过渡。
- **模板选择**：工具栏下拉可选“自动 / 各版式模板”，用于上传和示例审核；实时检测模式隐藏模板下拉。
- **图像叠加层**：检测框与签名栏用 DOM 叠加在原图上（不是把框画死进图片），可分别开关
  「检测框 / 签名栏」，随主题变色、随图片缩放对齐。
- **流水线**：右侧按「防伪来源 → 单号有效性 → 签名检测 → 签名栏位置/客户签收栏位 → 质量分级 → 信息比对」
  展示逐层状态与耗时。审核会在签名检测前先校验单号是否存在于物流库；单号无效（查无此单号
  或未识别到单号）时提前结束，后续的签名检测、签名栏位置、质量分级、信息比对均显示“跳过”，
  不再执行签名检测、位置校验、质量分级和完整信息比对。
- **识别信息**：右侧“识别信息”卡片显示时间/公司/单号/客户；信息比对结果仍参与判决和
  流程状态（“信息比对”步骤），但界面已不再显示字段对照/编辑栏。
- **质量分级**：清晰度、完整性的判定置信度进度条（悬浮指标卡显示占位概率）。
- **传统指标**：拉普拉斯方差、填充率、最大连通域占比、碎连通域数、笔画宽度、墨迹占比。
- **上传回单**：左上“上传回单”卡片保留玻璃拖拽区，可点击选择或拖入多张图片/多页 PDF，
  下方保留输入来源与自动裁边/透视校正；回单卡片右上角“上传图片”按钮是同一上传入口的快捷方式。
- **回单列表**：卡片标题为“回单”，初始载入 40 张示例；列表显示序号和单号，序号颜色按真值
  （合格/不合格）区分。上传的图片直接并入当前列表顶部（不再单独显示批量队列卡片），
  行内显示“待处理/推理中/合格/不合格/失败”等状态，完成后优先显示识别单号。卡片右上角
  “清理”删除当前列表所有回单（仅清空当前页面列表，刷新后会重新载入示例；不会删除服务端文件）。
- **批量审核**：上传多张图片/PDF 后进入后台异步队列逐页推理；期间右上结果卡原来的“等待审核”
  灰色背景显示为进度条，文字变为“批量审核中”，并在右侧显示处理帧数；完成后回单行显示识别单号
  和结论，并自动打开第一张结果。
- **放大 / 下载标注图**：标注图由后端 `annotate()` 生成，含中文结论条；按钮在查看器右下角。
- **深链**：`/?sample=ms_00001.jpg` 打开即审核；`?still=1` 关闭动效（截图/录屏用）。
- **实时检测**：顶栏「实时检测」在当前查看器内切换近距离摄像头检测（`/camera` 只是同一
  页面的旧链接）；预检、最新连续 3 帧滚动窗口、叠加框、结论与信息比对同步刷新，详见第 10 节。
- **查询物流信息**：顶栏「查询物流信息」打开 `/logistics`，按公司、客户、单号、发货地址、
  收货地址和日期范围筛选，结果表格分页请求最新 200 条。
- **新建物流订单**：顶栏「新建物流订单」打开 `/generator`，填写公司、客户、发货地址、
  收货地址后自动生成单号、日期、防伪二维码和回单 PDF，并写入物流库与签发登记表；详见第 16 节。

![批量审核进度](docs/ui-batch.png)

**接口**

除 `/api/auth/*` 和 `/api/health` 外，页面/API 都需要登录会话（`sigaudit_session` cookie）。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/login`、`/register` | 登录/注册页（已登录时 `/login` 跳回首页） |
| POST | `/api/auth/login` | JSON `{"username":"admin","password":"123456"}`，成功后设置会话 cookie |
| POST | `/api/auth/register` | JSON `{"username":"...","password":"..."}`，注册普通账号并自动登录 |
| POST | `/api/auth/logout` | 结束当前会话并清除 cookie |
| GET | `/api/auth/me` | 返回当前登录用户，未登录时 401 |
| GET | `/` | 前端页面（上传审核 + 实时检测；需登录） |
| GET | `/static/<file>` | 静态资源 |
| GET | `/camera` | 兼容旧链接，返回同一主页面（不自动打开摄像头） |
| GET | `/logistics` | 查询物流信息页面（别名 `/logistics/query`、`/logistics.html`） |
| GET | `/generator` | 新建物流订单页面（别名 `/orders/new`、`/new-order`） |
| GET | `/api/health` | 模型与流水线状态（公开） |
| GET | `/api/samples` | 回单示例（40 张，带真值） |
| GET | `/sample/<name>` | 示例图片 |
| GET | `/api/templates` | 模板列表（前端下拉用） |
| POST | `/api/precheck` | 实时客户签收栏特写预检：反光/阴影/空白、二维码、签名与是否可开始滚动采样；可选 `enhance=auto/always/off` |
| POST | `/api/camera/frame` | 实时滚动窗口：每次上传 1 帧；服务端缓存逐帧结果、窗口始终滑动到最近连续 3 帧，返回综合结论（不足 3 帧返回 `sampling`）；固定客户签收栏特写；可选 `enhance=auto/always/off`、`info=0/1` |
| POST | `/api/audit` | 审核：multipart `file=` 或 JSON `{"sample":"..."}`；支持 `annotated=0`、`position=template/layout/none`、`closeup=1`、`rectify=1`、`enhance=auto/always/off`；可按需传 `order_no=0`、`names=0`、`info=0` 关闭对应环节；默认先查单号有效性，无效时提前返回，不执行签名检测/质量分级 |
| POST | `/api/audit_consensus` | 一次性上传 2~4 帧做多帧综合（离线队列/批处理/调试） |
| POST | `/api/jobs` | 提交图片/多页 PDF 异步批处理任务 |
| GET | `/api/jobs/<id>` | 查询批处理进度与结果 |
| GET | `/api/logistics/search` | 按公司/客户/单号/发货地址/收货地址/日期范围查询物流记录 |
| GET | `/api/logistics/meta` | 物流库公司与总条数 |
| POST | `/api/logistics/orders` | 新建物流订单：JSON `company/customer_name/sender_address/receiver_address`（可选 `order_no/date`），自动单号 + 回单 PDF + 写入物流库/签发登记表 |
| POST | `/api/generate` | 兼容旧路径；功能同 `/api/logistics/orders`，可手填 `order_no/date` |

返回同时包含扁平字段（兼容）与分层结构：`detections` / `slot` / `quality` / `timings` / `gt`。

**当前预览与验证**

- `docs/ui-login.png`：登录/注册页（默认管理员 `admin` / `123456`）。
- `docs/ui-light.png` / `docs/ui-dark.png`：主页面审核 `ms_00001.jpg`（合格，右侧显示识别信息）。
- `docs/ui-batch.png`：批量审核中，8 张上传图片并入“回单”列表，结果卡进度条显示 5/8（62.5%）。
- `docs/ui-provenance.png`：`hwr_00001.jpg` 无防伪码，显示“防伪来源不通过”。
- `docs/ui-camera.png`：页面内实时检测（回单特写，新订单测试回单）。
- `docs/ui-generator.png`：新建物流订单页（生成 SR2 二维码与回单）。
- `docs/ui-logistics.png`：物流信息查询页。
- `docs/ui-apk-new-order.png`：Android 2.0.7 真机测试新版 SR2 二维码新订单：Qwen 兜底检出 `吴锦雯`，`7861` 信息核对一致，结论合格。
- `docs/ui-apk-settings.png`：Android 2.0.7 设置页：图像增强为开关，无底部说明和保存按钮，修改即自动保存。
- `docs/new-order-signed.png`：本次信息核对验证使用的 SR2 二维码签名回单（订单 `YD20261214001`，客户 `吴锦雯`）。
- 预览图由无头 Chrome 按当前页面截取；移动端截图见 `docs/ui-apk-*.png`。

---

## 8. 实测指标

所有数字来自本机（12 核 CPU，无 GPU）实际运行，评测脚本可复现：
`tools/evaluate.py`、`tools/eval_position.py`、`tools/benchmark.py`。

### 8.1 阶段1 签名检测（测试集 307 张：合成回单 150 + 文档扫描 37 + 中英文手写 120）

| 权重 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | 图像级准确率 |
| --- | --- | --- | --- | --- | --- | --- |
| Alifgala YOLOv11（开源预训练，未微调） | 0.091 | 0.027 | 0.530 | 0.113 | 0.186 | 25.4% |
| YOLOv8n v1（抽象连笔 + 公开数据） | 0.875 | 0.621 | 0.890 | 0.876 | 0.883 | 97.7% |
| **YOLOv8n v2（+ 中英文手写，部署）** | **0.925** | **0.683** | **0.924** | **0.922** | **0.923** | **99.35%** |
| YOLOv8s（旧数据，备选） | 0.902 | 0.612 | 0.889 | 0.908 | 0.898 | 98.7% |

验证集（379 张）：YOLOv8n v2 mAP@0.5 = 0.966 / mAP@0.5:0.95 = 0.725。
加入中英文手写数据后（训练集 1057 → 1617 张），测试集 mAP@0.5 +5 个点、
图像级准确率 97.7% → 99.35%。部署 v2；`signature_yolo_v1.pt`、
`signature_yolo_s_best.pt` 保留作对比，换权重只需改 `detector.weights` 一行。

> **SAHI 是开关，不是默认**：在合成回单上强制切片反而让图像级准确率从 98.3% 掉到
> 80.0%、空白回单上产生 12 个误检 —— 切片把表格线/印章局部放大，偏离训练尺度。
> 因此 `use_sahi: auto`、`sahi_min_side: 6000`，只有 ≥6000px 的超大扫描件才默认切片。
>
> 但**手机随手拍**是另一回事：签名相对整幅照片很小（806×1086 的纸面照片里签名仅占
> 2.7% 面积），整图置信度常常 < 0.4。因此加了**低置信度二次切片兜底**：整图已有候选框
> 且分数 < 0.5 时再跑一遍 512 切片，取更高分；框几何取两次结果的并集（切片框常只框住
> 一条横画，直接拿去算质量会误判"断裂"）。兜底只在"已有候选框"时触发，避免空白单据
> 被切片误检；合成的清晰回单不会触发，端到端耗时不变。那张真实照片：
> 整图 0.292 → 切片兜底 0.598 → 补数据重训后 **0.685**。

### 8.2 阶段2 位置校验（真值框输入，隔离检测噪声，测试集 122 张有签名样本）

| 方法 | 准确率 | 说明 |
| --- | --- | --- |
| 模板规则 | **100%**（117/117 通过 + 5/5 拒绝） | 版式固定时的首选，零训练 |
| 版面分析 | **90.2%** | 无模板时的备选，9 个漏拒 + 3 个漏放 |

中英文手写评测集（200 张）上位置校验准确率 100%（中文 99 张、英文 78 张）。

### 8.3 阶段3 质量分级（验证集 271 个 ROI，抽象连笔 + 中英文手写 + 公开数据预标注）

| 分类头 | 验证准确率 | ROC-AUC | 双阈值 (hi / lo) | 自动判定准确率 |
| --- | --- | --- | --- | --- |
| 清晰度 | 96.7% | 0.989 | 0.982 / 0.022 | 98.4% |
| 完整性 | 92.6% | 0.970 | 0.337 / 0.190 | 93.9% |

训练 30 epoch（前 4 轮冻结骨干），训练集 1267 个 ROI（合成 836 + 手写 709 + 真实预标注 264），
验证集双头平均 **94.65%**。与旧版对比：完整性 AUC 0.929 → 0.970、准确率 89.7% → 92.6%。

阈值用 `calibrate_thresholds.py --target-pass-recall 0.96` 标定：真实照片的清晰度概率
0.99 恰好落在旧高阈值 0.9945 的"不确定"区，略放宽后通过；验证集上 pass 召回
95.1% → 96.0%，reject 召回不变（75%），自动判定准确率不变。

### 8.4 端到端审核（合成测试集 150 张，与训练集不重叠）

> 这里的判决准确率在**质量维度**（检测 / 位置 / 清晰度 / 完整性）测量：`evaluate.py audit`
> 默认隔离防伪门控（`--with-provenance` 可打开）。默认运行时还会强制验防伪码，
> 所测合成/手写集合没有防伪码，会全部判"不合格（未检测到防伪码）"；带码样本见第 9 节。

| 指标 | 数值 |
| --- | --- |
| **判决准确率**（合格/不合格与真值一致） | **92.7%** |
| 有无签名 | 100% |
| 位置 | 100% |
| 清晰度 | 100% |
| 完整性 | 96.6% |
| 判决分布 | 合格 70 / 不合格 72 / 转人工 8 |
| 单张耗时 | 平均 81 ms，P95 79 ms（少数低置信样本触发切片兜底时约 2 s） |

混淆明细：`pass->pass` 69、`reject->reject` 70、`pass->manual` 4、`reject->manual` 4、
`pass->reject` 2、`reject->pass` 1。误放（不合格判合格）从 6 张降到 **1 张**。

### 8.5 推理性能（25 张合成回单，空闲 12 核 CPU）

> 下表为原 PyTorch 检测基线的实测位置，便于与 SAHI 对照；当前默认检测已切换为
> ONNX 640（直接 onnxruntime，避免首次导入 ultralytics 约 30s，启动由约半分钟降到数秒），
> 质量分类器仍为 PyTorch MobileNet。

| 推理模式 | 阶段1 检测 | 阶段3 质量 | 端到端均值 | P95 | 吞吐 |
| --- | --- | --- | --- | --- | --- |
| **PyTorch 检测基线（含防伪码校验）** | 50.8 ms | 7.3 ms | **512.6 ms** | 622.4 ms | **1.95 张/秒** |
| 强制 SAHI 切片（含防伪码校验） | 793.7 ms | 9.7 ms | 1251.1 ms | 1732.9 ms | 0.8 张/秒 |
| 关闭防伪码（`--no-provenance`） | 54.1 ms | 8.7 ms | **91.9 ms** | 110.8 ms | **10.9 张/秒** |

切片比整图慢 **14 倍**且准确率更低 —— 这是把 `use_sahi` 默认设为 `auto` 的实测依据。
兜底只在低置信样本上付这个代价，正常回单不受影响。`position.template: auto` 为了识别
版式会把图缩到 1100px 做一次版面匹配（约 +20 ms）；已知版式时直接写模板名可省掉这部分。

防伪码识别先从底部左右角裁剪扫描（zxing-cpp + OpenCV，能解 2K/竖屏画面里偏小的码），
再用微信开源 QR 检测器（半分辨率，带超分）、zxing/OpenCV 整图兜底；有码样本约 40~120 ms，
无码样本因要搜兜底路径约 0.2~0.6 s。批量 1000 张约 9~10 分钟；如果历史回单都已确认带码，
把 `provenance.enabled` 关闭可回到 ~92 ms/张。

ONNX 导出链路已验证（检测 + 质量，质量输出与 PyTorch 最大误差 1.6e-5）。默认检测改用
ONNX 640 后可直接由 onnxruntime 运行，不再触发 ultralytics 首次导入的长等待；`quality`
默认仍走 PyTorch MobileNet，若把 `quality.checkpoint` 改为 `.onnx` 可进一步缩短启动。
`configs/deploy_onnx.yaml` 提供检测 + 质量全 ONNX 的部署配置。

### 8.5.1 界面交互加速

- 抬头 OCR：快速引擎限制检测长边 1280、关闭方向分类器、4 线程；字段缺失才回退默认
  引擎/整图。40 张示例平均抬头 OCR 从约 1.99s 降到约 0.66s。示例库的抬头结果按图片
  内容哈希缓存在 `data/sample_fields_cache.json`，启动时校验哈希后加载，示例点击不再
  重复跑抬头 OCR。上传审核时抬头 OCR 与检测/质量推理并行，减少串行等待。
- OCR 结果按图片内容缓存；`data/sample_fields_cache.json` 只缓存固定示例，上传图片不会
  写入磁盘。服务启动时会预热两套 OCR 引擎，避免第一张回单额外承担模型加载。
- 检测默认 ONNX 640：服务启动不再导入 ultralytics；40 张示例首张结果（含防伪码/信息
  比对）通常约 0.3s，上传首张约 1s 量级，第二张起明显更快。

### 8.6 训练耗时（CPU）

| 任务 | 配置 | 耗时 |
| --- | --- | --- |
| 阶段1 YOLOv8n v1 | 14 epoch，512px，batch 16 | 0.95 小时 |
| 阶段1 YOLOv8n v2（+ 中英文手写） | 10 epoch，512px，batch 16 | 0.91 小时 |
| 阶段1 YOLOv8s | 6 epoch，448px，batch 12 | 0.65 小时 |
| 阶段3 质量分类器 v1 | 30 epoch，224px，batch 32 | 17.5 分钟 |
| 阶段3 质量分类器 v2（+ 中英文手写） | 30 epoch，224px，batch 32 | 22 分钟 |
| 合成回单生成 | 1000 张 | ~4 分钟 |
| 中英文手写回单生成 | 800 张 | ~2 分钟 |

### 8.7 复现实验

```bash
source scripts/env.sh
python tools/evaluate.py detect --weights weights/signature_yolo_best.pt --split test --imgsz 512
python tools/evaluate.py detect --weights weights/signature_yolo_v1.pt --split test --imgsz 512
python tools/eval_position.py --n 150 --method both
python tools/calibrate_thresholds.py           # 只读评估，不加 --write-* 不改权重
python tools/evaluate.py audit --split test
python tools/eval_handwriting.py --data data/handwriting_eval
python tools/eval_cn_signature.py
python tools/analyze_detector_by_source.py
python tools/benchmark.py --n 30 --compare-sahi
```

### 8.8 中英文手写签名支持（本轮新增）

**数据**：`tools/gen_handwriting_receipts.py` 生成 800 张训练 + 200 张评测回单。
中文字体：AR PL UKai（楷体）/ 汉仪相思体 / NotoSerif；英文：Z003 花体。
每张带清晰/模糊、完整/断裂、栏内/栏外、有/无签名标签，版式与合成回单一致
（`data/handwriting` 训练、`data/handwriting_eval` 评测）。

**评测集（200 张：中文 99 / 英文 78 / 无签名 23）前后对比：**

| 指标 | 中文 前 → 后 | 英文 前 → 后 |
| --- | --- | --- |
| 检测框召回 | 0.879 → **1.000** | 0.987 → **1.000** |
| TP 平均置信度（原始） | 0.656 → **0.822** | 0.761 → **0.815** |
| TP 平均置信度（校准后） | — → **0.978** | — → **0.975** |
| 误检框数 | 163 → **0** | 45 → **0** |
| 位置准确率 | 0.869 → **1.000** | 1.000 → 1.000 |
| 清晰度准确率 | 0.915 → **0.989** | 0.952 → **1.000** |
| 完整性准确率 | 0.455 → **0.938** | 0.622 → **0.987** |
| 端到端判决准确率 | 0.586 → **0.828** | 0.500 → **0.910** |
| 无签名回单 | 23/23 判对 | — |

中文判决准确率没到 90%，主要是 5 张清晰签名落在阈值带内被判"待人工"、8 张"应拒"
被判待人工、4 张漏放 —— "转人工"是安全出口而非误判；只统计自动判定的部分，
中文 95.3%、英文 98.5%。

**其他验证**

- 80 张楷体中文评测集（全部清晰完整）：合格 16 → **65**，不合格 52 → **2**，
  转人工 12 → 13（`tools/gen_cn_signature_set.py`、`data/cn_signature`）。
- 你发的真实照片（806×1086，桌面背景 + 横线纸）：整图原始 0.292 → 切片兜底 0.598 →
  补数据后 0.685 → 低置信增强 **0.748**（校准后 **0.95**），判决合格。
- 合成回单端到端：90.7% → **92.7%**，误放 6 → 1。

**仍存在的限制**：训练用字是渲染出来的手写风格字体（楷体/相思体/花体），真实连笔、
涂改、大角度倾斜、其他文字（日/韩/阿拉伯等）未覆盖；真实手机照片仍建议人工复核。
最有价值的下一步是收 100~300 张真实中英文回单微调（现有流程可直接复用）。

### 8.9 置信度校准与低置信增强（本轮）

**问题**：YOLO 原始分类分数偏保守。验证集上原始分数 0.8 以上的框实际几乎全部命中
（precision≈1.0），但界面上 0.8 容易被误认为"置信度低"；更麻烦的是真实手写/暗光照片
往往原始分只有 0.5~0.7。

**做法**：

1. `tools/fit_calibration.py` 在检测验证集（379 张、355 个预测框）上拟合 Platt 映射
   `sigmoid(a·logit(p)+b)`，写入 `configs/detector_calibration.json`；
   Brier 分数验证集 0.065→0.046、测试集 0.068→0.052（越低越好，排序不变、mAP 不变）。
2. 展示与决策使用校准后置信度；原始分数保留在 `Detection.raw_score`、API 的
   `best_score_raw` / `det_score_raw`、CSV 同名字段。`decision.min_det_score` /
   `manual_below_score` 仍按原始分数配置，流水线用同一校准函数映射阈值，判定门槛不变。
3. 增加低置信增强兜底：原始 top < `enhance_below`（0.75）时，再对灰度图和 BGR 最大通道
   做一次检测；只有与当前最佳框有重叠、且分数更高的候选才替换，避免换到背景错误目标。

**结果**：中文手写检测置信度均值 0.822 → **0.978**，英文 0.815 → **0.975**；
公开真实手写验证集 Brier 略降；真实手机照片原始 0.685 → 0.748、校准后 **0.95**。
合成/手写测试集的框召回、位置/质量准确率与端到端判决准确率均保持不变。

> 注意：`configs/detector_calibration.json` 是针对当前权重拟合的。更换检测权重后请重跑
> `python tools/fit_calibration.py`；若找不到校准文件，系统会自动退回原始分数。

### 8.10 低光增强（本轮）

**问题**：手机在弱光下拍回单时，签名笔画暗、噪声大，检测器常直接漏检
（真实样例 `data/samples/user_photo_1.png` 压暗后 top-1 为空）。

**做法**（`src/sigaudit/enhance.py`，在图片进入 YOLO 前执行）：

1. 亮度/对比度检测：平均亮度 < `dark_luma`（85），或“偏暗（<140）+ 低对比（p95-p5<65）”
   才触发；正常白底回单整图对比度天然很低，靠亮度约束避免误启用。结果写入
   `Stage1Result.enhanced`。
2. 处理链：自适应 gamma（把均值抬到 `target_luma=120`）→ CLAHE（clip 2.0、8×8）
   → fastNlMeans 降噪 → 非锐化掩模。只改 LAB 的亮度通道，不改尺寸/几何，向后兼容。
3. 只在流水线入口做一次，检测/位置/质量共用同一张增强图；检测器收到
   `pre_enhanced=True` 时跳过原有的灰度/最大通道兜底，避免重复处理。

**结果**（`tools/bench_lowlight.py`，测试集 32 张/34 个签名框，模拟低光=亮度×0.26–0.44+噪声+模糊）：

| 设置 | 框召回 | 图级召回 | 平均置信度 |
| --- | --- | --- | --- |
| 正常光照，不增强 | 100% | 100% | 0.806 |
| 低光，不增强 | 70.6% | 75.0% | 0.692 |
| 低光，auto 增强 | **88.2%**（+17.6pp） | **90.6%** | 0.713 |

正常光照样本（21 张）强制增强 A/B：召回保持 100%，平均置信度 0.814→0.803，
因此默认 `auto` 不改变白天行为。极暗照片即使检测恢复，质量层仍可能判“清晰度不合格”
并给出重拍建议；需要端到端放行时可调 `enhance.mode: always` 或放宽质量阈值。

**质量阈值重标定（低光图专用）**：质量模型没见过“增强后”的输入分布，同一张清晰
签名在增强域的概率会整体下移（60 张低光样本：清晰类均值 0.761、5% 分位 0.079），
导致检测恢复了却被判“模糊”。因此对增强图单独启用
`quality.enhanced_clarity_hi: 0.70`（只覆盖 clarity 的 pass 阈值，low 不动）。
在 59 张低光 ROI 上对比：0.85 时漏判清晰 28 张、模糊误放行 2 张；0.70 时漏判 24 张、
误放行仍 2 张，故取 0.70。注意该阈值只能缓解“概率轻度下移”的情况；若增强后模型
仍给出极低概率（<0.05，说明模型在增强域把清晰签名当成模糊），靠调阈值救不回来，
需要重训质量模型或改进增强链。极端欠曝（均值 <45）即使增强也可能仍判 uncertain，
属预期行为；需要可改走人工复核。

### 8.11 过曝/强光增强（本轮）

**问题**：逆光、闪光灯或白天强光直射时，回单整体被抬亮、高光截断，黑色签名被冲成
浅灰，YOLO 在过曝图上召回下降（测试集模拟过曝：框召回 92.1%、图级 97.2%）。

**做法**（`src/sigaudit/enhance.py`，与低光增强共用同一入口）：

1. 触发条件：平均亮度 ≥ `bright_luma`（215）且暗像素（<100）占比 ≤ `bright_dark_ratio`
   （0.001，即墨迹几乎被冲淡）。正常白底回单有大量深色文字/二维码，`dark_ratio` 不会
   低于阈值，因此不会误触发；结果写入 `Stage1Result.enhanced`，`reason="overexposed"`。
2. 处理链：LAB 亮度通道固定 gamma（1.6，压暗中间调）→ CLAHE（clip 3.0、8×8）→ 可选
   锐化。不降噪（过曝噪声已被高光截断掩盖），不改几何。
3. 只在流水线入口做一次，检测/位置/质量共用同一张增强图，规则与低光分支一致。

**结果**（`tools/bench_overexposure.py`，测试集 36 张/38 个签名框，模拟过曝=×1.15–1.35
+100–130 亮度偏移+高光截断+轻微模糊）：

| 设置 | 框召回 | 图级召回 | 平均置信度 | 触发增强图片 |
| --- | --- | --- | --- | --- |
| 正常光照，auto | 100% | 100% | 0.809 | 0/36 |
| 过曝，不增强 | 92.1% | 97.2% | 0.764 | — |
| 过曝，auto（当前参数） | **92.1%** | **97.2%** | **0.776** | 36/36 |

参数扫描（7 组 gamma/clip/sharpen）显示：带锐化（0.35）会让框召回掉到 89.5%；
`gamma=1.6 + clip=3.0 + sharpen=0` 召回与不增强持平、置信度略升，故采用该组默认值。
单图冒烟：模拟过曝（均值 251.9、dark_ratio 0.0003）触发，对比度 8→27，耗时约 124ms；
原图（均值 148.8）不触发。增强前后对比见 `outputs/overexposed_test.png`（由复跑脚本在本地生成，不入库）。

**注意**：质量模型同样没见过“过曝增强后”的输入分布，过曝照片即使检测恢复，清晰度仍可能
被判 uncertain/不合格；需要时按 8.10 的 `quality.enhanced_clarity_hi` 思路放宽，或走人工复核。
参数全部可配：`enhance.bright_luma / bright_dark_ratio / bright_gamma / bright_clip_limit /
bright_sharpen`。

## 9. 防伪码校验（默认开启：无有效码即不合格）

> 默认配置 `provenance.enabled=true`、`decision.require_provenance=true`、
> `registry=data/issued/ledger.jsonl`。无有效防伪码的图片一律判不合格；调试或质量评测时
> 可用 `--no-provenance` 关闭（`evaluate.py` / `eval_handwriting.py` 默认已隔离该门控）。

**先纠正一个前提**：可见水印是**可以**被 AI 模仿的（生成模型能画出同样图案，修图也能擦掉）。
真正"仿不来"的是**密钥**。所以这里做成"签发端贴带签名的防伪二维码 → 审核端验签 + 查登记表"：

```
签发(持密钥):  订单号 --HMAC-SHA256--> token --> 二维码贴到回单 --> 登记表存 order_id
审核(同密钥):  解二维码 --> 验签 --> 查登记表(订单是否存在) --> valid / invalid / missing
决策:          require_provenance=true 时，只有 valid 才合格；missing/invalid 一律不合格
```

二维码识别依次尝试：底部左右角 2x 裁剪（zxing-cpp + OpenCV）、opencv-contrib 的微信开源
QR 检测器（半分辨率 + 超分）、zxing-cpp 整图、OpenCV 整图。任一可用即可；缺少 zxing-cpp
或微信 QR 模块时会自动跳过对应路径，功能不受影响。

为什么这样设计：
- 生成模型/修图工具能画或擦任何**看得见**的图案，但拿不到密钥就算不出合法签名；
- 载体用二维码而不是 LSB/DCT 隐写：隐写一打印一拍照就丢，二维码能过拍摄；
- 审核端只认"验签 + 登记表"，不靠"水印长得像不像"。

**演示**（`tools/provenance_demo.py`，12 张中英文手写回单，同一版式）：

| 集合 | 说明 | 验签结果 | 端到端判决 |
| --- | --- | --- | --- |
| `issued` | 正常签发 | valid 12/12 | 合格 12/12 |
| `unmarked` | 未贴防伪码（AI 生成 / 翻拍图同样没有） | missing 12/12 | 不合格 12/12 |
| `fake_qr` | 用错误密钥签的二维码 | invalid 9 / missing 3 | 不合格 12/12 |
| `tampered` | 二维码被涂糊 | missing 12/12 | 不合格 12/12 |
| `copied_qr` | 真防伪码复制到另一张回单 | valid 12/12 | 合格 12/12 ⚠ 已知局限 |

```bash
# 签发（写登记表）
python tools/issue_receipt.py --input data/handwriting_eval/images --limit 20 \
    --out data/issued --ledger data/issued/ledger.jsonl
# 只验码
python tools/verify_provenance.py --input data/issued/images --ledger data/issued/ledger.jsonl
# 审核（默认即开启防伪校验；可指定登记表）
python scripts/run_audit.py --input 你的回单.jpg --registry data/issued/ledger.jsonl
# Web 演示（默认开启；示例库中未签发样本会显示“未检测到防伪码”）
python app/webapp.py --port 7860
```

![防伪校验](docs/ui-provenance.png)

### 打印测试对

`tools/make_print_pair.py` 生成 A4 回单（300dpi），两份内容完全相同、只有二维码有无不同。
版式为打印测试单独设计：**无红章、无姓名、不印签名**（签收栏留空，打印后可自己手写），
单号/日期、备注、二维码各占独立区域，无文字重叠。

| 文件 | 说明 |
| --- | --- |
| `outputs/print/receipt_with_qr.pdf` / `.png` | 带防伪码，订单 `YD900001`，已登记 |
| `outputs/print/receipt_without_qr.pdf` / `.png` | 同款、无二维码，对照用 |
| `outputs/print/ledger.jsonl` | 该订单的签发记录（也已并入 `data/issued/ledger.jsonl`） |

```bash
# 重新生成（可选 --signature scribble 放一个不带姓名的抽象签名）
python tools/make_print_pair.py --signature none --out outputs/print --order-id YD900001
```

拍照后验证：

```bash
python scripts/run_audit.py --input 照片.jpg --registry outputs/print/ledger.jsonl
# Web：python app/webapp.py（默认开启防伪校验）
```

预期：`with_qr` → 防伪来源 valid；`without_qr` → missing、判不合格。
注意签收栏为空时系统会报"未检测到签名"（防伪来源仍显示 valid）；先在签收栏手写签名再拍照，
或用 `--signature scribble` 生成一版可自动通过的。

**局限（重要）**

- 它回答的是"**来源是否可信**"，不是"这张图是不是 AI 生成的"。AI 生成图、翻拍旧回单、
  扫描件都没有合法码，都会被判不合格 —— 缺码 ≠ 一定是 AI。
- **复制攻击**：把真回单的二维码剪贴到伪造画面上，验签仍会通过（上表 `copied_qr`）。
  下一步把 token 绑定订单内容（订单号/金额/签名区域哈希），登记表做一次性使用与重复检测。
- 密钥管理：演示密钥 `configs/anti_counterfeit.key` 首次运行自动生成（chmod 600），
  生产应放签发服务端；最好换非对称签名（审核端只留公钥），这样审核端泄露不致命。
- 二维码要够大才稳定解码（本实现 `ratio 0.12`，约 2.5cm），太小会自动放大重试。
- 前提是**回单由贵司系统签发**；如果回单不是自己打印的，这个方案落不了地，
  只能退回"AI 生成图像检测"这类不可靠手段（不在本项目中）。

---

## 10. 实时检测（页面内摄像头与本地摄像头脚本）

提供两种接入方式，识别逻辑与单张审核完全一致（防伪码 → 检测 → 位置 → 质量 → 决策）。

### 10.1 页面内实时检测（推荐，零安装）

1. 先执行 `./scripts/mysql_start.sh` 启动项目 MySQL，再执行 `./start.sh`（或 `python app/webapp.py --port 7860`）；
2. 打开 `http://127.0.0.1:7860`，点击顶栏「实时检测」，并按浏览器提示允许摄像头权限；
   再次点击顶栏「实时检测」退出实时模式；
3. 实时检测固定为客户签收栏特写，请让签名栏和防伪码同时清晰入镜，不需要拍整张回单，
   也不要贴得过近，以免近距失焦或裁切。

![实时检测](docs/ui-camera.png)

处理方式沿用特写模式：页面先以低分辨率调用 `/api/precheck`（约每 0.45 秒一次）检查
反光/阴影/空白、二维码和签名；预检就绪后，采集高清帧并提交 `/api/camera/frame`
（滚动帧约每 0.5 秒一次），服务端始终只保留并综合最近连续 3 帧：每来一帧窗口滑动一帧，
不足 3 帧时返回 `sampling`；逐帧审核后取判定最佳的一帧出结论，不做平均值。特写模式跳过整页
位置校验，并使用客户签收栏特写质量 TTA；当前页面实时预检与滚动帧固定使用自动图像增强。

浏览器实时画面会叠加签名框、签名栏框和防伪码框，右侧同步显示结论、流水线、识别信息和
信息比对；实时模式下查看器工具栏提供摄像头选择，模板下拉隐藏。回单移走、画面变空白，
或二维码/签名不再就绪时，旧结论会失效为“未就绪”，恢复后从新的连续 3 帧重新采样。

浏览器摄像头要求**安全上下文**：`http://127.0.0.1` / `localhost` 或 HTTPS。手机用局域网 IP
访问 `http://192.168.x.x:7860` 时浏览器会禁用摄像头；手机端请使用 `mobile_camera/` 的
Android APK，电脑端局域网访问可改用 10.2 的本机脚本或配置 HTTPS。

### 10.2 USB / 手机 / RTSP 摄像头（本地脚本）

```bash
# 电脑 USB 摄像头（第 0 个；没有显示环境时加 --no-display）
python scripts/camera_audit.py --source 0

# 手机当网络摄像头：Android 安装 "IP Webcam" 等，手机与本机同一局域网
python scripts/camera_audit.py --source http://192.168.1.23:8080/video

# 网络摄像头 RTSP
python scripts/camera_audit.py --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101"

# 实时摄像头固定客户签收栏特写：把签名栏和防伪码同时贴近镜头
python scripts/camera_audit.py --source 0

# 服务器/录制：不弹窗，逐帧写 JSONL，每 30 个结果存一张标注截图
python scripts/camera_audit.py --source 0 --no-display --jsonl outputs/camera.jsonl --snapshot-every 30

# 临时关闭防伪码（仅调试；默认开启，和单张审核一致）
python scripts/camera_audit.py --source 0 --no-provenance
```

- 实时窗口：按 `q` / `ESC` 退出，按 `s` 保存当前帧（标注 jpg + 结果 json）；
  检测权重同样可换 ONNX。实时模式固定为客户签收栏特写，位置校验跳过；`--closeup` 仅为兼容旧命令保留。
- 实时性能：视画面分辨率与内容约 2~5 帧/秒。默认会请求高分辨率
  （`--width 1920 --height 1080`，摄像头不支持则自动取最接近的；需要更高分辨率可手动加大）；
  脚本会打印实际采集尺寸。
  脚本仍然是逐帧完整审核路径；低分辨率预检、最新 3 帧滚动窗口和特写质量 TTA 在页面的
  实时检测中实现。
- 手机方案：把 `IP Webcam` 的 HTTP(MJPEG) 地址填到 `--source`；RTSP 摄像头直接填 URL。
  脚本通过 OpenCV 直接取流，不需要浏览器摄像头权限。
- **实时特写 vs 整页上传**：页面实时检测/本地脚本固定拍客户签收栏特写，不再要求整张回单；批量上传和
  `/api/audit` 仍可处理整页图。若整页图片在 1080p 下防伪码只有约 2 像素/模块，需要更高分辨率
  （≥2560×1440 或 4K）、原生变焦，或使用实时特写让签名和防伪码贴近镜头。

---

## 11. 做过的对照实验（含失败项）

保留失败结论，避免后续有人重复踩坑：

| 实验 | 结论 |
| --- | --- |
| 强制 SAHI 切片 vs 整图推理 | 全量：切片把图像级准确率从 98.3% 打到 80.0%、误检 0→12、慢 13 倍；2339px 最大回单 100% vs 80%。300dpi A4（2480×3508）上 auto 切片 25 框/0.790/3.5s，整图 1 框/0.826/0.17s。**阈值提到 6000px**。 |
| 质量分类器加 ROI 边界抖动（模拟检测框误差） | 端到端 85.3% → 81.3%，**反而变差**，未采用。验证集均值也从 93.9% 降到 92.4%。 |
| 放宽双阈值（`target-reject-recall` 0.75→0.50） | 自动判定准确率基本不变（88.9%→89.1%），但转人工 6→13，**未采用**。 |
| 开源基线直接用于回单 | Alifgala YOLOv11 测试集 mAP@0.5 仅 0.144、召回 21%，**必须微调**。 |
| YOLOv8s 用 lr0=0.01 微调 | 训练发散（2 轮后 mAP 仍 0.005），降到 0.002 才可用 —— LR 需按模型容量调整。 |
| 中文手写签名（域外） | 发现：检测置信 0.83→0.48、完整性 47/80 误判断裂、端到端仅 20% 自动放行；根因是训练数据没有中文手写。已在 8.8 通过补数据修复。 |
| 补中英文手写数据重训 | 检测测试集 mAP50 0.875→0.925；手写评测集中文完整性 45.5%→93.8%、端到端 58.6%→82.8%；合成回单端到端 90.7%→92.7%。 |
| 低置信度二次切片兜底 | 真实手机照片检测置信 0.292→0.598（补数据后 0.685）；合成清晰回单不触发、耗时不变。 |

## 12. 已知限制

- 合成数据的签名笔迹是程序化生成的，风格多样性不及真实手写；接入真实回单后应优先
  用真实 ROI 重训质量分类器（`build_quality_dataset.py` 的 `--no-real` 关掉合成侧即可）。
- CPU 环境下检测器微调的 `imgsz`/`epochs` 做了裁剪；有 GPU 时按方案给的 20~30 epoch
  和 640 分辨率重训即可，训练脚本无需改动。
- 手写签名训练数据是字体渲染成的（楷体 / 汉仪相思体 / 花体），真实连笔、涂改、
  大角度倾斜、日韩等其他文字未覆盖；真实手机照片（有背景、低对比）仍建议人工复核
  （见 8.8）。
- 位置模块的模板坐标需要针对实际回单版式重新标注（`templates.yaml` 当前含合成版式、
  新版 A4 打印单模板 `print_a4` 与一个通用默认模板）。
- 页面实时检测受 CPU 推理速度和采集分辨率限制；浏览器摄像头仅在 localhost/HTTPS 下可用。
  手机端请使用 `mobile_camera/` 的 Android APK（流程一至四在手机本地推理）；电脑端局域网
  访问可改用 `camera_audit.py` 或配置 HTTPS。实时检测固定客户签收栏特写；整页图防伪码
  物理像素不足时，需要更高的摄像头分辨率或原生变焦。
- 手写检测的**原始 YOLO 分数**仍低于合成字（中文约 0.82、公开真实手写约 0.60~0.84）；
  当前界面显示的是校准后的概率。若要让原始模型分数本身更高，需要用真实手写签收单
  微调检测器（现有 800 张渲染手写数据只能覆盖到一定程度）。


---

## 13. 采集端、批处理与离线队列优化

- **统一前端/启动**：上传审核、实时检测、回单列表和离线队列都在 `index.html` 一个前端内，
  顶栏「实时检测」在当前查看器内切换取景；默认配置使用 MySQL，先执行 `./scripts/mysql_start.sh`
  启动项目内 MySQL，再执行 `./start.sh` 启动 7860 主服务和 7861 手机信息查询服务。
- **拍照端预处理**：`capture.py` 自动定位有明显背景的纸张四边并做透视校正；对整页扫描件
  不误裁边。校正后的框、签名栏、二维码框通过逆单应矩阵映射回原图，叠加层坐标不变。
- **现场质量提示**：空白、反光/高光、阴影/光照不均、对焦/清晰度；拍照直接给“靠近、避开反光、
  调整光线”的提示，不替代最终阶段3质量分级。
- **二维码优先与自动放大**：预检先快速查二维码；低分辨率解不出时裁剪二维码区域放大重试；
  仍失败提示靠近/特写。空白帧和无码帧直接跳过重型签名检测，不反复跑完整流水线。
- **仅客户签收栏特写 + 最新 3 帧滚动窗口**：页面实时检测固定客户签收栏特写（无整页/模板模式），
  预检就绪后持续提交高清帧；服务端窗口始终只保留最近连续 3 帧，逐帧完整审核后**取最佳帧**
  出结论（防伪码有效 > 有签名 > 合格 > 质量 > 置信度），不做三帧平均；保留签名多数保护
  （少数帧有签名时合格降为待人工，但不会清空签名框）；不足 3 帧返回 `sampling`。特写跳过
  位置校验和整页透视校正；质量分级使用多裁切 ROI TTA，检测低置信时追加增强视图，滚动帧
  漏检时用预检签名框做当前帧 ROI 复核。预检帧按 1600 长边、滚动帧按 1920 长边采集，滚动帧约 0.5 秒一帧。
- **批处理入口**：CLI `run_audit.py` 支持图片/目录/**多页 PDF**，`--workers` 多进程、`--rectify`
  透视校正；Web 首页支持多张图片/PDF、来源选择（手机/扫描仪/高拍仪/PDF）、自动裁边。
- **异步任务队列**：Web `/api/jobs` 在后台上传、逐页审核、轮询进度；不阻塞 HTTP 请求；
  上传图片直接加入回单列表，批量审核期间右上结果卡以背景进度条显示进度。
- **离线队列**：IndexedDB 保存待审核文件/批处理任务；任务保存 `job_id`，断网后继续轮询、
  页面刷新后恢复，联网自动补传（`queue.js`）。实时检测断网时会在界面提示预检/审核失败，
  不进入离线队列。
- **验收指标**：`benchmark.py` 与 `acceptance_report.py` 现在同时输出 **P95 延迟、吞吐量、
  单票成本**（CPU 成本可配）；P95 目标 ≤1000ms。当前回归基线要求业务指标不下降。
- **模型更新回归**：换权重后执行 `python tools/regression_check.py --refit --with-detection`
  （或 `--quick` 复用现有结果），会重新拟合 Platt 校准并核对审核、手写、性能与 Brier 指标。
- **测试**：`tools/consensus_test.py` 覆盖多帧最佳帧与签名多数保护；`tools/rolling_window_test.py`
  直接验证窗口在 `[好,好,好] → [好,好,空] → [好,空,空] → …` 的每次滑动后都只保留
  最近连续 3 帧；`tools/closeup_test.py` 验证 12 张特写帧在特写模式下全部通过，并对照
  旧整页位置校验的误拒数。前端预览用无头 Chrome 按当前页面重新截取。

---

## 14. Windows 环境（本机实测）

原 `scripts/env.sh` / `setup_env.sh` 是 Linux 版（bash + micromamba）。Windows 上用等价的
PowerShell 脚本，环境装在 `env\venv`，**复用本机 Anaconda 已有的 torch**（含 CUDA），
避免重下 2GB+ 的 GPU 轮子：

```powershell
# 从零重建（幂等，可重复执行；缺 torch 时会直接报错提示）
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1

# 每开一个新终端先激活（等价于 source scripts/env.sh）
. .\scripts\env.ps1

# 单张审核 / 批量 / Web 演示
python scripts\run_audit.py --input data\samples\user_photo_1.png --no-provenance
python scripts\run_audit.py --input data\synthetic\images --limit 100 --out outputs\batch --no-provenance
python app\webapp.py --port 7860        # 打开 http://127.0.0.1:7860
```

不想敲命令：**双击项目根目录的 `启动演示.bat`** 即可——它会检测 7860 端口，未启动就拉起
演示服务（新开一个 python 控制台窗口），就绪后自动打开浏览器；停止服务就是关掉那个窗口。
只想用命令行时，也可以双击 `启动演示.bat` 后不关窗口，或在 PowerShell 里执行上面的命令。

实测组合：Python 3.9.7（Anaconda）+ torch 2.7.1+cu118（RTX 4060 Laptop，CUDA 可用）+
ultralytics 8.4.239 + opencv 4.10.0 + numpy 1.26.4。

两个与 Linux 版不同、容易踩的点：

- **zxing-cpp**：3.x 在 Python 3.9 上没有预编译轮子，直接 `pip install` 会触发 CMake 源码编译并失败。
  `setup_env.ps1` 用 `--only-binary=:all:` 装到 2.2.0；它是可选依赖，缺失时二维码解码会自动退回
  OpenCV 实现，主流程不受影响。升级到 Python 3.10+ 后可装 3.x。
- `scripts\env.sh` 里的 `LD_LIBRARY_PATH`、`TMPDIR` 等是 Linux 专用；Windows 脚本只设置
  `PATH` / `PYTHONPATH` / `OMP_NUM_THREADS`，其余保持系统默认。

---

## 15. 单号识别、签名姓名与物流数据库比对

本次合并 Qunikin 分支后新增：

- **回单抬头/单号识别**：`order_no.py` 识别公司、订单号、时间；Web 单张接口和批量任务都会带回
  `order_no / company / order_time`，回单列表（示例与上传）优先展示单号。
- **签名姓名识别**：`sign_text.py` 只识别客户签收姓名（多签模板的客户栏或单签签名）；
  结果写入 `sign_text` 并在“识别信息”卡片展示。`/api/audit` 可传 `names=0` 关闭；
  `/api/camera/frame` 带 `info=1` 时会识别姓名并执行信息比对，实时帧可通过 `info=0` 关闭。
- **角色过滤**：`active_roles: [customer]`；多签模板里的司机签字在质检前被过滤，
  不进入 `multisign` 输出、姓名 OCR、界面或决策。单签仍按客户签收展示。
- **物流信息比对**：`info_match.py` 将单号/公司/时间/客户名与物流表比对，结果写入
  `info_match` 并参与最终判决；结果仍显示在流程的“信息比对”步骤及结论中，
  前端不再显示逐字段对照/编辑卡片。
  当前默认配置使用项目内 MySQL 8.4 物流库（`database.backend: mysql`，库 `logistics`、表
  `logistics_info`，地址 `127.0.0.1:3306`，root / 密码 `123456`）。启动项目 MySQL：

```bash
source scripts/env.sh
./scripts/mysql_start.sh
./scripts/mysql.sh -uroot -p123456 < database/schema.sql   # 首次初始化/重建表结构
```

  如果已有旧表缺少地址列，执行一次：

```sql
USE logistics;
ALTER TABLE logistics_info
  ADD COLUMN sender_address VARCHAR(255) NOT NULL DEFAULT '' AFTER customer_name,
  ADD COLUMN receiver_address VARCHAR(255) NOT NULL DEFAULT '' AFTER sender_address;
```

  可从仓库数据集 meta 重新导入/补齐记录（MySQL 模式默认会补跑缺失日期 OCR）：

```bash
python tools/import_logistics_db.py
```

  本地 JSONL 仍作为备用后端（`database.backend: local`，`data/logistics_info.jsonl`，
  由仓库数据集 meta 生成），无需 MySQL；本地数据文件缺失或单号不存在会按未找到处理。

- 批量任务现在也执行抬头 OCR、客户姓名 OCR 与信息比对，结果字段与单张审核一致；
  单号校验在签名检测之前完成，单号无效时批量结果同样直接跳过签名检测；后台批处理按图逐页运行。
  新建物流订单页在 MySQL 模式下会把新订单写入 `logistics_info`；
  切回本地库时写入 `data/logistics_info.jsonl`（已存在的订单不覆盖）。客户名只来自签名 OCR，
  不从二维码补位。

- 单号/姓名 OCR 依赖 `rapidocr_onnxruntime`；未安装时服务仍可启动，只是关闭相应文字识别。
- 示例库启动时不逐张跑 OCR，单号先取缓存/元数据，真正审核时再识别并缓存，避免拖慢启动。

---

## 16. 新建物流订单与物流查询

### 16.1 新建物流订单

![新建物流订单](docs/ui-generator.png)

顶栏「新建物流订单」或 `/generator`（别名 `/orders/new`）打开页面。填写 **公司、客户、
发货地址、收货地址** 后点击“新建订单”：

- **单号/日期**：单号自动按 `YD<YYYYMMDD><序号>` 生成，日期默认当天；API 仍支持可选
  `order_no/date` 覆盖，便于历史单据迁移/测试。
- **回单 PDF**：使用 `print_a4` 系列版式生成 A4 回单；公司、客户、单号、日期及收发地址
  写入版式，二维码贴在“防伪码”框内。
- **页面结果**：显示订单摘要、校验码和二维码；提供“下载 PDF”“在新窗口预览”两个入口，
  页面不内嵌整张回单预览。
- **物流库/登记表**：生成订单后写入物流库（当前默认 MySQL `logistics_info`；可切换本地 JSONL）和签发登记表
  `provenance.registry`（默认 `data/issued/ledger.jsonl`），后续审核可按单号查询/比对，
  通过防伪校验的回单也可立即在审核端使用。
- **二维码内容**（`SR2` 可读格式，示例）：
  ```
  SR2
  客户名: 张三
  公司: 伟星集团物流有限公司
  单号: YD20261217001
  日期: 2026-12-17
  校验码: 04D1B97A899632E152D6B2F4
  ```
  校验码是 `客户名 / 公司 / 单号 / 日期` 的 HMAC-SHA256（截取 12 字节、24 位十六进制），
  密钥来自 `provenance.key_path`；篡改任一字段都会使校验码不匹配。
- **审核端兼容**：`verify_token` 同时支持原有 `SR1.<payload>.<sig>` 和新的 `SR2` 可读
  格式；`SR2` 解出的 `id / customer_name / company / date` 会进入 `ProvenanceResult.payload`，
  并继续按签发登记表查订单号。旧模板的 SR1 二维码不受影响。
- **API**：
  ```bash
  curl -X POST http://127.0.0.1:7860/api/logistics/orders \
    -H 'Content-Type: application/json' \
    -d '{"company":"伟星集团物流有限公司","customer_name":"张三","sender_address":"广东省广州市黄埔区开创大道189号","receiver_address":"山东省青岛市市南区解放路832号3栋"}'
  ```
  返回 `company / customer_name / order_no / date / sender_address / receiver_address`、
  `auto_order_no`、`verification_code`、`qr_content`、`pdf_base64`、`preview_png_base64`、
  `qr_png_base64` 等字段。`/api/generate` 作为旧路径保留，功能相同。
- **打印模板照片的签名栏定位**：上传拍照回单时，若纸张外轮廓检测失败/被图片边缘截断，
  审核流水线会用回执上的防伪二维码四角反解页面单应，重新定位客户签收栏框，避免把
  签名栏叠加到错误位置；无二维码时仍回退到纸张透视/模板映射结果。
- **安全注意**：新建订单接口等价于签发端，能签发可通过防伪门控的回单。服务默认只监听
  `127.0.0.1`；如果用 `--host 0.0.0.0` 暴露到局域网，请在外层做访问控制，不要直接把
  `/generator`、`/api/logistics/orders`、`/api/generate` 暴露给不可信网络。接口要求
  `Content-Type: application/json`（避免浏览器 simple-request CSRF）。服务现已内置登录与会话
  认证，但若暴露到局域网仍建议在访问控制层再加限制。

### 16.2 查询物流信息

![查询物流信息](docs/ui-logistics.png)

顶栏「查询物流信息」或 `/logistics`（别名 `/logistics/query`）打开页面。支持按公司、客户、
单号、发货地址、收货地址以及日期范围筛选，表格显示单号、快递公司、客户名、时间、发货地址、
收货地址。页面默认读取最新 200 条，筛选通过 `/api/logistics/search`，公司列表通过
`/api/logistics/meta`；本地 JSONL 与 MySQL 后端均可使用。

手机端需要字段核对时只读调用 7861 的 `/api/mobile/info?order_no=`，由手机端本地比对；
7861 服务不执行核对，也不再接受旧的 `POST /api/mobile/verify`。手机端说明见
[mobile_camera/README.md](mobile_camera/README.md)。
