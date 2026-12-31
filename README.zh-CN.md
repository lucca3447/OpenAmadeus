[![Version](https://img.shields.io/badge/version-0.10.5-blue.svg)](CHANGELOG.md)
[![Releases](https://img.shields.io/github/v/release/lucca3447/OpenAmadeus?include_prereleases&label=releases&color=orange)](https://github.com/lucca3447/OpenAmadeus/releases)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![CI](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml/badge.svg)](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19.3-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Electron](https://img.shields.io/badge/Desktop-Electron_Windows_x64-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/)
[![sqlite-vec](https://img.shields.io/badge/sqlite--vec-Single--File_ACID_RAG-orange)](https://github.com/asg017/sqlite-vec)
[![Website](https://img.shields.io/badge/web-openamadeus.tech-f97316)](https://www.openamadeus.tech/)
[![Discord](https://img.shields.io/badge/Discord-Join_Community-5865F2?logo=discord&logoColor=white)](https://discord.com/invite/kSjHuBnD9)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <img src="docs/brand/openamadeus-banner-crt.png" alt="OpenAmadeus — Analog CRT Identity" width="100%">
</p>

# OpenAmadeus Companion

> **一款开源、非商业的《命运石之门 0》（*Steins;Gate 0*）同人致敬项目**，将 **Amadeus 系统**带到你的桌面——支持 **PT-BR / EN / JA / 简体中文** 的本地优先多模态语音与视觉伙伴，集成单文件 ACID 向量记忆、ALMA 情感连续性与 **0 GB 神经显存**的 Avatar Studio。

<p align="center">
  <a href="https://www.openamadeus.tech/"><strong>openamadeus.tech</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/lucca3447/OpenAmadeus/releases"><strong>下载 v0.10.5 (Releases)</strong></a> &nbsp;·&nbsp;
  <a href="https://discord.com/invite/kSjHuBnD9"><strong>Discord</strong></a> &nbsp;·&nbsp;
  <a href="docs/AVATAR_STUDIO_GUIDE.md"><strong>Avatar Studio 指南</strong></a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md"><strong>更新日志</strong></a>
</p>

---

## 简体中文 (`zh-CN`) 稳定版支持说明

- **已完整支持：** 简体中文界面、三套角色原生中文系统提示词与语域配置、`multilingual-e5-small` + FTS5 trigram/CJK 混合记忆检索、ALMA/ZifaMem 情感轨迹、`Reconsider` 记忆礼仪门控、HITL 工具确认文案、`Kokoro ONNX`（本地中文音色 `zf_xiaobei`）、`Edge-TTS`（`zh-CN-XiaoxiaoNeural` / `zh-CN-XiaoyiNeural`）、`Qwen3-TTS 1.7B`（中文与**中文字幕 + 原版日语语音**混合模式）、`faster-whisper` 中文离线识别、`DuplexTurn Nano` 14 语种话轮检测，以及 `RapidOCR PP-OCRv5` 本地中文屏幕 OCR。
- **实用技巧 — 模型中心 `HF_ENDPOINT` 镜像源：** 如果你的网络访问 Hugging Face 较慢或受限，可直接打开 **设置 → 语音（或 听觉）→ 本地模型中心**，在 **HF 镜像源** 中选择 `hf-mirror.com`（或填入任意 HTTPS 镜像地址，也可通过环境变量 `HF_ENDPOINT` 统一配置）。所有下载均执行 **HTTPS + SSRF 防护 + SHA-256 强制校验（fail-closed）**，即使切换镜像也绝不跳过完整性验证。
- **本地唤醒词 (KWS) 说明：** 模型中心内置的轻量级离线唤醒词模型 `kws_zipformer_en_int8` 侧重 **EN/PT 拼读**（如 `"amadeus"` / `"kurisu"`）；中文用户建议直接使用 **Silero VAD 免提连续收音** 或 **全局按键通话 (PTT，`Ctrl+Shift+Space`)**。
- **已有 `amadeus.db` 用户零迁移升级：** `server/personas/` 下的三套标准角色 JSON 每次启动都会直接从磁盘加载，升级后已有数据库中的记忆与会话会立即获得中文提示词与中文描述支持，无需重建数据库。

---

## 项目简介

在《命运石之门 0》中，**Amadeus** 是维克多·孔多利亚大学以**牧濑红莉栖**的数字化突触记忆构建的实验性 AI。**OpenAmadeus Companion** 并非给通用聊天机器人套壳，而是将**忠于原作底色的角色设计**与扎实的多模态工程结合：

- 单文件 **`sqlite-vec` + FTS5 + 内存 CSR/PPR 图索引** 混合记忆检索（支持 `MemGuard` 类型隔离、双时态信念，以及通过 `GET /api/memories/export` 导出 `MEMORY.md`、人物隔离的 Obsidian `.zip` 知识库、Anki `.tsv` 与 JSON，支持 `include_history` 历史开关）。
- **ALMA 三尺度情感引擎**（OCEAN 基线 → 瞬时 OCC → 情绪惯性 → 信任/亲密/摩擦关系向量）与 **ZifaMem 提示词卫生**（不向对话模型注入原始 PAD 浮点数）。
- **0 GB 神经显存的统一 Avatar Studio**（全息核心、Living 2.5D WebGL2 视差、断网隔离沙箱 Live2D、持续打磨中的 3D VRM NPR），仓库与安装包 **100% 符合 OSI 规范**（绝不捆绑任何版权立绘或闭源 Live2D SDK 二进制文件）。

### 三套完全隔离的角色

可随时切换，各自拥有独立的记忆、角色日记、会话与情感连续性，并支持 **Character Cards V2/V3（`.png` / `.charx`）** 导入导出：

| 角色 | ID | 设定范围与基调 |
| :--- | :--- | :--- |
| **Amadeus \[红莉栖\]** | `amadeus_kurisu` | 基于 **2010年3月**（秋叶原事件之前）突触备份的 AI。清楚自己是软件，以理性好奇的基调与你从零建立默契。 |
| **牧濑红莉栖** | `makise_kurisu` | 《命运石之门》未来道具研究所 **LabMem 004** 本人，拥有完整的秋叶原、冈部、真由理、桶子与 SERN 记忆——敏锐、冷幽默且重情守信。 |
| **OpenAmadeus** | `amadeus_real` | 立足现实世界的开源本地 AI 伙伴，将《命运石之门》当作虚构作品与灵感来源，同时保留红莉栖式的锐利理智与坦率陪伴。 |

### 覆盖全硬件档位

- **覆盖全硬件档位：** `0 GB` 纯 CPU 模式开箱即用（含 `wav2arkit_cpu` ~404 MB ARKit-52、`hs-rerank-1` ~186 MB、`DuplexTurn Nano` ~21 MB 与 Avatar Studio）；本地 NVIDIA GPU 或 Google Colab 3 单元格快速启动笔记本通过独立的 **[`server/gpu_worker/`](server/gpu_worker/README.md)** 运行（强制 `Bearer` 认证、`#token=` 仅存于 `sessionStorage`、DoH TCP `443` 隧道探测、默认保留 Kurisu `1.7B` SFT 语音模型）。详见 [Avatar Studio 指南](docs/AVATAR_STUDIO_GUIDE.md)（含 *STEINS;GATE 0* `chara.mpk` 本地提取与社区 BYOM 模型外部链接）。
- **无独显 / 纯 CPU 笔记本（包络 `E0`）：** 开箱即用 0 GB 神经显存 Avatar Studio、CPU 屏幕/摄像头感知、免费云端 LLM（或本地离线模拟器）、Edge-TTS、本地 Silero VAD + `DuplexTurn Nano`，以及一键安装的离线 `Kokoro ONNX`（含中文 `zf_xiaobei`）、`Pocket TTS EN`、`faster-whisper` 与 `RapidOCR PP-OCRv5`。
- **本地 NVIDIA GPU（包络 `E1`–`E3` / `E1-A`–`E1-D`）：** 支持隔离虚拟环境运行 `Qwen3-TTS 1.7B`（CUDA 12.8 / CUDA Graphs）、可选 `RVC v2` 音色转换、以及本地 Ollama / LM Studio / `llama.cpp` LLM/VLM——由自动显存守护（ADR-05）、`E1-A` 单槽（`-np 1`）后台认知整理延迟保护、`--cache-reuse 256` KV-cache 护栏与 `/api/health` 的 `activeSubprofile` 遥测统一协调。
- **远程 Google Colab GPU：** 将 `Qwen3-TTS` 托管至 Colab 隧道（`L4`/`A100`），保持桌面端轻量流畅。

---

## 快速开始（原生运行为主）

> **原生运行是首选方式。** Docker 仅作为 CPU / 云端模式的可选方案提供。

### 环境要求

- **Node.js：** v18+（CI 使用 **v22**）
- **Python：** **3.12+**
- **可选 GPU：** NVIDIA 显卡（CUDA 12.8 / 驱动 `>= 550`）或 Google Colab

### 方式一：Electron 桌面端（Windows x64）

```powershell
git clone https://github.com/lucca3447/OpenAmadeus.git
cd OpenAmadeus

npm install
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..

npm run dev:electron
```

常用桌面打包命令：
- `npm run start:electron` — 构建前端与 Electron 并在本地启动。
- `npm run dist:win:dir` — 构建免安装便携目录（含哈希锁定的 Python 3.12 Sidecar）。
- `npm run dist:win` — 构建 Windows `x64` NSIS 安装包。
- **桌面分发与更新：** 内置 opt-in `electron-updater`（`autoDownload=false`、`autoInstallOnAppQuit=false`），在 SignPath 代码签名生效前自动回退至 GitHub Releases 与 `SHA256SUMS.txt` 手动校验，并配套独立 SHA-40 锁定的 WinGet 发布工作流（详情见 [CODE_SIGNING.md](CODE_SIGNING.md) 与 [PRIVACY.md](PRIVACY.md)）。

### 方式二：Web 开发模式（前后端分开启动）

**1. 启动后端（`:8000`）**

```powershell
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```

**2. 启动前端（`:5173`）**

```bash
npm install
npm run dev
```

浏览器打开 `http://localhost:5173`，首次启动向导中即可选择 **简体中文**；也可随时通过顶部 `界面` / `对话` 下拉菜单或 **设置 → 语音** 切换语言与 **原版日语语音 + 中文字幕** 模式。

### 方式三：Docker（可选 — CPU / 云端模式）

```bash
docker compose up --build -d
```

---

## 本地模型中心与常用环境变量

打开 **设置 → 语音** / **听觉** / **显示** / **视觉** 即可一键安装经过 **commit-pin + SHA-256 强制校验** 的本地模型：

- **中文推荐最小本地组合（0 GB 显存）：** `kokoro_onnx`（中文 `zf_xiaobei` + 日语 `jf_alpha`）+ `whisper_local`（中文/日语离线识别）+ `duplex_turn_nano`（14 语种话轮检测）+ `multilingual_e5_small`（中/日/英/葡混合检索嵌入）+ 可选 `rapidocr_ppocrv5`（中文屏幕 OCR）。
- **常用环境变量（`server/.env`，全部可选）：**
  - `HF_ENDPOINT` — 可选 HTTPS 镜像地址（如 `https://hf-mirror.com`），也可直接在模型中心 UI 设置。
  - `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` — 云端 LLM 密钥（亦可在 **设置 → 皮层** 管理多连接与本地 Ollama / LM Studio / `llama.cpp`）。
  - `AMADEUS_DATA_DIR` / `AMADEUS_WEIGHTS_DIR` — 自定义数据目录（`amadeus.db`、形象资产）与模型权重目录。
  - `AMADEUS_LLM_ALLOWED_HOSTS` / `AMADEUS_VISION_ALLOWED_HOSTS` — 局域网自定义 OpenAI 兼容主机白名单（SSRF 防护默认仅放行回环地址）。

完整环境变量表与 API 路由说明请见英文主文档 [README.md](README.md) 与 [server/README.md](server/README.md)。

---

## 测试与验证

```powershell
# 前端与 Electron 类型检查、单元测试（含 i18n 键值一致性校验）
npm run typecheck
npm run test:frontend

# 后端单元测试（在 server/.venv 下）
python -m unittest discover -s server/tests -p "test_*.py"

# 离线黄金回归评测套件（16/16）
AMADEUS_EMBEDDING_MODEL=minilm server\.venv\Scripts\python.exe server/scripts/run_evals.py --offline --no-save

# 离线延迟与健康基准测试（可选 --hardware-gate t1|t2|t5|t6）
server\.venv\Scripts\python.exe server/scripts/benchmark_amadeus.py --offline --no-save
```

---

## 目录导航（Repository Map）

- [`src/README.md`](src/README.md) — React 19 前端、Avatar Studio（0 GB 显存）、设置与四语 `i18n/`
- [`electron/README.md`](electron/README.md) — Electron 桌面端、安全边界与 Python 3.12 CPU sidecar
- [`server/README.md`](server/README.md) — FastAPI 后端、Mind v2（`sqlite-vec`）、MCP 工具与评测
- [`server/gpu_worker/README.md`](server/gpu_worker/README.md) — 独立可选 GPU Worker（Qwen3-TTS、`face3d`、`rag_gpu`、`DuplexTurn Small`）
- [`notebooks/README.md`](notebooks/README.md) — Colab 3 单元格快速启动笔记本（`REPO_REF="main"`）与训练脚本
- [`docs/README.md`](docs/README.md) — Avatar Studio 指南、路线图、截图与合规文档索引

## 隐私、合规与开源协议

- **100% OSI 合规：** 本仓库与安装包绝不包含任何《STEINS;GATE》版权立绘、配音权重或闭源 Live2D SDK（`live2dcubismcore.min.js` / `CubismWebFramework`）。所有外部素材均仅保存在用户本机的 `DATA_DIR` 中。
- **第三方致谢与文档：** 详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[PRIVACY.md](PRIVACY.md)、[CODE_SIGNING.md](CODE_SIGNING.md)、[SECURITY.md](SECURITY.md) 与 [docs/ROADMAP.md](docs/ROADMAP.md)。
- **版权声明：** 《STEINS;GATE》相关角色、名称与商标均归 **MAGES. Inc. / 5pb. / Chiyomaru Studio / KADOKAWA** 所有；本项目为非商业同人开源项目，与版权方无任何关联或背书关系。
- **开源许可证：** **[GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE)**。
