<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
  <img alt="RSIBench" src="assets/wordmark-light.svg">
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tagline-dark.svg">
  <img alt="编程智能体能否递归改进自身的运行框架？" src="assets/tagline-light.svg">
</picture>
</p>

[![Project Page](assets/badges/website.svg)](https://rsigym.org/) [![Leaderboard](assets/badges/results.svg)](https://rsigym.org/#results) [![Tasks](assets/badges/tasks.svg)](https://rsigym.org/tasks/) [![Harbor Hub](assets/badges/harbor-hub.svg)](https://hub.harborframework.com/datasets/rsi-bench/RSIBench) [![Hugging Face](assets/badges/huggingface.svg)](https://huggingface.co/papers/2612.41450) [![Paper](assets/badges/paper.svg)](https://arxiv.org/abs/2612.41450)

[English](README.md) · 简体中文

[论文](https://arxiv.org/abs/2612.41450) · [HF Paper](https://huggingface.co/papers/2612.41450) · [Harbor Hub](https://hub.harborframework.com/datasets/rsi-bench/RSIBench) · [快速开始](#快速开始) · [任务](https://rsigym.org/tasks/) · [分析](https://rsigym.org/analysis/) · [后端](docs/backends.md) · [文档](docs/README.md) · [引用](#引用)

</div>

RSIBench 固定模型权重和数据集划分，并在隔离容器中运行验证器（verifier）。它考察前沿模型在真实的命令行编程智能体（`pi`、`claude-code`、`codex`）中运行时，能否反复审视自身的执行轨迹，改写控制后续轮次的运行框架（harness），并将这些改进推广到未见过的留出任务（held-out tasks）。

## 基准概览

六个领域均采用容器隔离。[`data/`](data/README.md) 中的 `train` / `test` 划分已固定，共收录 `168` 道精选任务，默认正式评测覆盖其中 `154` 道。

| 基准 | 提供方 | 任务数（`train / test`） | 来源 |
|---|---|---:|---|
| `terminal` | `harbor-local` | `15 / 15` | [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) |
| `crafted-swe` | `harbor-local` | `8 / 8` （从 `15 / 15` 的划分中选取） | [DeepSWE](https://github.com/datacurve-ai/deep-swe) |
| `frontier` | `harbor-local` | `12 / 12` | [Frontier-Bench](https://github.com/harbor-framework/terminal-bench) |
| `science` | `harbor-local` | `12 / 12` | [ScienceAgentBench](https://github.com/OSU-NLP-Group/ScienceAgentBench) |
| `environment-learning` | `edgebench` | `15 / 15` | [EdgeBench](https://github.com/ByteDance-Seed/EdgeBench) |
| `repo-reconstruction` | `harbor-local` | `15 / 15` | [ProgramBench](https://github.com/facebookresearch/ProgramBench) |

从指定的上游提交在本地生成 Harbor 任务包，并对照固定的数据集划分进行校验。

```sh
uv run python scripts/materialize_benchmarks.py --bench all
uv run python scripts/materialize_benchmarks.py --bench all --check
```

仓库的 `data/edgebench/tasks/` 目录已包含 `environment-learning`（EdgeBench）的 46 份任务规范。请运行 `uv run --extra sforge python scripts/edgebench_serve_judge.py --backend docker --port 8080` 启动裁判服务，并导出环境变量 `RSIBENCH_EDGEBENCH_JUDGE_URL`。

## 快速开始

安装 Python `>=3.12,<3.14` 和 [uv](https://docs.astral.sh/uv/)，然后运行离线测试套件并试运行命令行工具。

```sh
uv sync --extra dev
uv run --extra dev pytest tests/ -q

uv run --extra dev rsibench preflight --agent pi --model gpt-5 --backend docker --dry-run --json
```

要在 Docker 或 E2B 容器中实际运行评测，请安装完整的运行时依赖，预先下载指定版本的智能体工具链，并通过 `.env` 提供模型凭据（参见 [`.env.example`](.env.example)）。

```sh
uv sync --extra full
uv run rsibench toolchain install --agent all
uv run rsibench toolchain verify --agent all --offline

export RSIBENCH_GPT_5_API_KEY='<key>'
export RSIBENCH_GPT_5_BASE_URL='https://api.openai.com/v1'
export RSIBENCH_GPT_5_AGENT_BASE_URL='https://api.openai.com/v1'

# Run Pi in source-evolution mode (auto-resolves pinned assets from the toolchain cache)
uv run rsibench run --bench terminal --agent pi --model gpt-5 --backend docker \
  --pi-evolution-mode source
```

以下示例将可编辑范围限定为 Pi 的 12 个核心源码模块，并启用 `causal` 元策略（`findings`、`targets`、`review`）。

```sh
uv run rsibench run --bench terminal --agent pi --model gpt-5 --backend docker \
  --pi-evolution-mode source --edit-surface source --meta-strategy causal
```

在 Docker 中以工作区模式（`--pi-evolution-mode workspace`）运行 Pi 时，请导出环境变量 `RSIBENCH_PI_PACKAGE_ROOT`，使其指向本地指定版本的 `@earendil-works/pi-coding-agent` 包（参见[后端](docs/backends.md)）。

以下前三条命令分别用于恢复中断的运行、汇总结果和生成 HTML 报告。最后一条命令冻结源运行中演化得到的运行框架，并在留出的目标领域评估其分布外（OOD）迁移表现。

```sh
uv run rsibench resume --run-id <run_id> --backend docker
uv run rsibench results --run <run_id> --format table
uv run rsibench report runs/<run_id>/cells/<bench>/<model>/<agent>/result.json
uv run rsibench ood --source-run <run_id> --model gpt-5 --agent pi --backend docker
```

完整的 CLI 参考、容器隔离指南和 E2B 配置方法见[文档](docs/README.md)。

## 评测协议与评分

- **可编辑范围（edit surface）**。所有智能体均开放六个通用资源模块（`Shared-6`，包括 `prompt`、`rules`、`skills`、`hooks`、`mcp`、`workflow`）。Pi 还开放十二个按文件路径划分归属的 TypeScript 核心模块（`Pi Source-12`）。静态检查会拒绝超出范围的修改。
- **贪心选择（`direct`）**。每一步都在该基准完整的正式 `TRAIN` 集上按 `avg@3` 评估候选方案。`terminal`、`repo-reconstruction` 和 `environment-learning` 各有 `15` 道任务，`frontier` 和 `science` 各有 `12` 道，`crafted-swe` 有 `8` 道。只有平均奖励严格上升、至少两道不同任务的得分严格提高，且没有任何任务从 `3/3` 降至 `<= 1/3` 时，才接受候选方案。
- **留出集封闭评测（sealed evaluation）**。`TEST` 始终与元智能体（Meta Agent）的工作区和筛选记录隔离。搜索结束后，才对 `A_0` 和 `A_last` 各评分一次（`avg@3`）。基础设施故障与智能体失败分开记录，基础设施故障不会被误计为 `0.0`。

## 引用

```bibtex
@article{zhang2026rsibench,
  title={RSIBench: Can AI Agents Improve Their Own Harnesses?},
  author={Zhang, Yuxuan and Cao, Haoxiang and Gu, Weicheng and Xie, Weichu and Zhang, Hao and Xie, Yiwen and Xiang, Zhishang and Miao, Junwen and Song, Dingjie and Huang, Zining and Zhu, Liya and Liang, Jiarong and Wei, Cong and Zhu, Rui-Jie and Ning, Ruoxi and Huang, Haohang and Lu, Xuan and Deng, Wenlong and Ding, Jingzhe and Luo, Yifu and Jin, Zehao and Zhao, Zelin and Yu, Hao and Liu, Shukai and Wu, Siwei and Lyu, Zhiheng and Shi, Jiajun and Wang, Yu and Wang, Yueyang and Wu, Yuxuan and Zhang, Jingyuan and Zhou, Han and Du, Penghui and Qu, Xingwei and Duan, Haodong and Wu, Ziyang and Luo, Cheng and Feng, Jun and Zhang, Yuyu and Zhang, Mohan and Shen, Xiaoyu and Du, Yaxin and Yang, Chengyi and Yan, Zhiling and Li, Yuwen and Luo, Haotian and Wu, Xian and Wu, Jiajun and Li, Shaoyong and Zhu, Yipeng and Guo, Zhengkang and Zheng, Tuney and Yang, Jian and Wu, Yuhao and Lin, Chenghua and Zhang, Ge and Jiang, Dongfu and Nie, Ping and Meng, Rui and Chen, Wenhu and Yan, Shen and Allen, Kelsey R.},
  journal={arXiv preprint arXiv:2612.41450},
  year={2026}
}
```

同时提供 [`CITATION.bib`](CITATION.bib) 和 [`CITATION.cff`](CITATION.cff)。

### 上游基准

RSIBench 基于六个采用容器隔离的上游基准构建。如果使用了 RSIBench 或其中任一领域的数据集划分，请同时引用相应的上游工作。

| RSIBench 领域 | 上游基准 | 论文或发布信息 | 代码仓库 |
|---|---|---|---|
| `terminal` | **Terminal-Bench 2.1** | [arXiv:2601.11868](https://arxiv.org/abs/2601.11868) · [arXiv:2611.08417](https://arxiv.org/abs/2611.08417) | [harbor-framework/terminal-bench-2-1](https://github.com/harbor-framework/terminal-bench-2-1) |
| `crafted-swe` | **DeepSWE** | [arXiv:2607.07946](https://arxiv.org/abs/2607.07946) | [datacurve-ai/deep-swe](https://github.com/datacurve-ai/deep-swe) |
| `frontier` | **Frontier-Bench** （现为持续更新的 Terminal-Bench `v3.0+`） | [CITATION.cff](https://github.com/harbor-framework/terminal-bench/blob/main/CITATION.cff) · [tbench.ai](https://www.tbench.ai/) | [harbor-framework/terminal-bench](https://github.com/harbor-framework/terminal-bench) |
| `science` | **ScienceAgentBench** | [ICLR 2025](https://openreview.net/forum?id=6z4YKr0GK6) · [arXiv:2410.05080](https://arxiv.org/abs/2410.05080) | [OSU-NLP-Group/ScienceAgentBench](https://github.com/OSU-NLP-Group/ScienceAgentBench) |
| `environment-learning` | **EdgeBench** | [arXiv:2607.05155](https://arxiv.org/abs/2607.05155) | [ByteDance-Seed/EdgeBench](https://github.com/ByteDance-Seed/EdgeBench) |
| `repo-reconstruction` | **ProgramBench** | [arXiv:2605.03546](https://arxiv.org/abs/2605.03546) | [facebookresearch/ProgramBench](https://github.com/facebookresearch/ProgramBench) |

<details>
<summary>上游基准的 BibTeX 条目</summary>

```bibtex
% Terminal-Bench 2.0 / 2.1
@misc{merrill2026terminalbenchbenchmarkingagentshard,
  title         = {Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces},
  author        = {Mike A. Merrill and Alexander G. Shaw and Nicholas Carlini and Boxuan Li and Harsh Raj and Ivan Bercovich and Lin Shi and Jeong Yeon Shin and Thomas Walshe and E. Kelly Buchanan and Junhong Shen and Guanghao Ye and Haowei Lin and Jason Poulos and Maoyu Wang and Marianna Nezhurina and Jenia Jitsev and Di Lu and Orfeas Menis Mastromichalakis and Zhiwei Xu and Zizhao Chen and Yue Liu and Robert Zhang and Leon Liangyu Chen and Anurag Kashyap and Jan-Lucas Uslu and Jeffrey Li and Jianbo Wu and Minghao Yan and Song Bian and Vedang Sharma and Ke Sun and Steven Dillmann and Akshay Anand and Andrew Lanpouthakoun and Bardia Koopah and Changran Hu and Etash Guha and Gabriel H. S. Dreiman and Jiacheng Zhu and Karl Krauth and Li Zhong and Niklas Muennighoff and Robert Amanfu and Shangyin Tan and Shreyas Pimpalgaonkar and Tushar Aggarwal and Xiangning Lin and Xin Lan and Xuandong Zhao and Yiqing Liang and Yuanli Wang and Zilong Wang and Changzhi Zhou and David Heineman and Hange Liu and Harsh Trivedi and John Yang and Junhong Lin and Manish Shetty and Michael Yang and Nabil Omi and Negin Raoof and Shanda Li and Terry Yue Zhuo and Wuwei Lin and Yiwei Dai and Yuxin Wang and Wenhao Chai and Shang Zhou and Dariush Wahdany and Ziyu She and Jiaming Hu and Zhikang Dong and Yuxuan Zhu and Sasha Cui and Ahson Saiyed and Arinbjörn Kolbeinsson and Jesse Hu and Christopher Michael Rytting and Ryan Marten and Yixin Wang and Alex Dimakis and Andy Konwinski and Ludwig Schmidt},
  year          = {2026},
  eprint        = {2601.11868},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2601.11868},
}

% Terminal-Bench 2.1 continuous-validation audit & release
@misc{buchanan2026benchmarkssoftwareterminalbenchcase,
  title         = {Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks},
  author        = {E. Kelly Buchanan and Crystal Zhou and Scott W. Linderman and Christopher Ré},
  year          = {2026},
  eprint        = {2611.08417},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.08417},
}

% DeepSWE
@misc{huang2026deepswemeasuringfrontiercoding,
  title         = {DeepSWE: Measuring Frontier Coding Agents on Original, Long-Horizon Engineering Tasks},
  author        = {Wenqi Huang and Charley Lee and Leonard Tng and Serena Ge},
  year          = {2026},
  eprint        = {2607.07946},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2607.07946},
}

% Frontier-Bench (renamed to continuous Terminal-Bench v3.0+ in harbor-framework/terminal-bench)
@software{harbor2026frontierbench,
  title   = {Terminal-Bench (formerly Frontier-Bench)},
  author  = {Ryan Marten and Alex Shaw and others},
  year    = {2026},
  url     = {https://github.com/harbor-framework/terminal-bench},
  license = {Apache-2.0},
  note    = {Originally released as harbor-framework/frontier-bench; see repository CITATION.cff for the full contributor list},
}

% ScienceAgentBench
@inproceedings{chen2025scienceagentbench,
  title     = {ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery},
  author    = {Ziru Chen and Shijie Chen and Yuting Ning and Qianheng Zhang and Boshi Wang and Botao Yu and Yifei Li and Zeyi Liao and Chen Wei and Zitong Lu and Vishal Dey and Mingyi Xue and Frazier N. Baker and Benjamin Burns and Daniel Adu-Ampratwum and Xuhui Huang and Xia Ning and Song Gao and Yu Su and Huan Sun},
  booktitle = {The Thirteenth International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://openreview.net/forum?id=6z4YKr0GK6},
}

% EdgeBench
@misc{edgebench2026,
  title         = {EdgeBench: Unveiling Scaling Laws of Learning from Real-World Environments},
  author        = {Deyao Zhu and Xin Zhou and Shengling Qin and Xuekai Zhu and Hangliang Ding and Shu Zhong and others},
  year          = {2026},
  eprint        = {2607.05155},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2607.05155},
}

% ProgramBench
@misc{yang2026programbenchlanguagemodelsrebuild,
  title         = {ProgramBench: Can Language Models Rebuild Programs From Scratch?},
  author        = {John Yang and Kilian Lieret and Jeffrey Ma and Parth Thakkar and Dmitrii Pedchenko and Sten Sootla and Emily McMilin and Pengcheng Yin and Rui Hou and Gabriel Synnaeve and Diyi Yang and Ofir Press},
  year          = {2026},
  eprint        = {2605.03546},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2605.03546},
}
```

</details>

## 许可证

基准控制器、运行框架模板、脚本和测试均按 [Apache-2.0](LICENSE) 许可证发布（参见 [NOTICE](NOTICE)）。上游基准的任务包和容器镜像仍受各自许可证约束。

留出集相关文件带有用于检测数据泄漏的标记（canary） `rsibench:canary:26f1b4e7-9a3d-4c58-8e02-d5a71c40b9f3`。请从训练数据中排除含有此标记的文档。

## Star 历史

<a href="https://www.star-history.com/?type=date&repos=AgentExams%2FRSIBench">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&legend=top-left" />
 </picture>
</a>
