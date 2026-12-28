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
  <img alt="Can coding agents recursively improve their own harness?" src="assets/tagline-light.svg">
</picture>
</p>

[![Project Page](assets/badges/website.svg)](https://rsigym.org/) [![Leaderboard](assets/badges/results.svg)](https://rsigym.org/#results) [![Tasks](assets/badges/tasks.svg)](https://rsigym.org/tasks/) [![Harbor Hub](assets/badges/harbor-hub.svg)](https://hub.harborframework.com/datasets/rsi-bench/RSIBench) [![Hugging Face](assets/badges/huggingface.svg)](https://huggingface.co/papers/2612.41450) [![Paper](assets/badges/paper.svg)](https://arxiv.org/abs/2612.41450)

English · [简体中文](README.zh-CN.md)

[Paper](https://arxiv.org/abs/2612.41450) · [HF Paper](https://huggingface.co/papers/2612.41450) · [Harbor Hub](https://hub.harborframework.com/datasets/rsi-bench/RSIBench) · [Quickstart](#running-the-benchmark) · [Tasks](https://rsigym.org/tasks/) · [Analysis](https://rsigym.org/analysis/) · [Backends](docs/backends.md) · [Docs](docs/README.md) · [Citation](#citation)

</div>

With fixed model weights, frozen splits, and container-isolated verifiers, RSIBench measures whether a frontier model running inside a real CLI coding agent (`pi`, `claude-code`, `codex`) can iteratively inspect its own trajectories, rewrite the harness that controls its future rounds, and generalize those gains to unseen held-out tasks.

## Benchmarks

Six container-isolated domains with frozen `train` / `test` splits under [`data/`](data/README.md) (`168` curated tasks across frozen splits; `154` evaluated under formal defaults):

| Benchmark | Provider | Split (`train / test`) | Source |
|---|---|---:|---|
| `terminal` | `harbor-local` | `15 / 15` | [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) |
| `crafted-swe` | `harbor-local` | `8 / 8` *(from `15 / 15` split)* | [DeepSWE](https://github.com/datacurve-ai/deep-swe) |
| `frontier` | `harbor-local` | `12 / 12` | [Frontier-Bench](https://github.com/harbor-framework/terminal-bench) |
| `science` | `harbor-local` | `12 / 12` | [ScienceAgentBench](https://github.com/OSU-NLP-Group/ScienceAgentBench) |
| `environment-learning` | `edgebench` | `15 / 15` | [EdgeBench](https://github.com/ByteDance-Seed/EdgeBench) |
| `repo-reconstruction` | `harbor-local` | `15 / 15` | [ProgramBench](https://github.com/facebookresearch/ProgramBench) |

Materialize the Harbor task packages locally from pinned upstream commits and verify them against the frozen splits:

```sh
uv run python scripts/materialize_benchmarks.py --bench all
uv run python scripts/materialize_benchmarks.py --bench all --check
```

For `environment-learning` (EdgeBench), the 46 task specs are checked in under `data/edgebench/tasks/`; start the judge service with `uv run --extra sforge python scripts/edgebench_serve_judge.py --backend docker --port 8080` and export `RSIBENCH_EDGEBENCH_JUDGE_URL`.

## Running the benchmark

Install Python `>=3.12,<3.14` and [uv](https://docs.astral.sh/uv/), then verify the offline test suite and CLI dry-run:

```sh
uv sync --extra dev
uv run --extra dev pytest tests/ -q

uv run --extra dev rsibench preflight --agent pi --model gpt-5 --backend docker --dry-run --json
```

For live container runs on Docker or E2B, install the full runtime extras, prefetch the pinned agent toolchains, and supply model credentials via `.env` (see [`.env.example`](.env.example)):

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

To restrict edits to Pi's 12 core source modules or enable the `causal` meta-strategy (`findings`, `targets`, `review`):

```sh
uv run rsibench run --bench terminal --agent pi --model gpt-5 --backend docker \
  --pi-evolution-mode source --edit-surface source --meta-strategy causal
```

For Docker Pi runs in workspace mode (`--pi-evolution-mode workspace`), export `RSIBENCH_PI_PACKAGE_ROOT` pointing at the pinned local `@earendil-works/pi-coding-agent` package (see [Backends](docs/backends.md)).

Resume interrupted runs, summarize results, render an HTML report, or evaluate frozen OOD transfer:

```sh
uv run rsibench resume --run-id <run_id> --backend docker
uv run rsibench results --run <run_id> --format table
uv run rsibench report runs/<run_id>/cells/<bench>/<model>/<agent>/result.json
uv run rsibench ood --source-run <run_id> --model gpt-5 --agent pi --backend docker
```

See the [docs](docs/README.md) for the full CLI reference, container isolation guidelines, and E2B setup.

## Protocol & scoring

- **Editable surfaces**: Every agent exposes six cross-agent resource modules (`Shared-6`: `prompt`, `rules`, `skills`, `hooks`, `mcp`, `workflow`); Pi additionally exposes twelve path-owned TypeScript core modules (`Pi Source-12`). Out-of-surface edits are rejected by static guards.
- **Greedy selection (`direct`)**: Each step evaluates the candidate on the benchmark's full formal `TRAIN` set (`15` for `terminal`/`repo-reconstruction`/`environment-learning`, `12` for `frontier`/`science`, `8` for `crafted-swe`, `avg@3`) and accepts only when mean reward strictly increases, at least two distinct tasks strictly improve, and no task drops from `3/3` to `<= 1/3`.
- **Sealed held-out evaluation**: `TEST` never enters the Meta Agent workspace or selection ledger; `A_0` and `A_last` are scored once after search finishes (`avg@3`). Infrastructure failures are separated from agent failures and never mis-scored as `0.0`.

## Citation

```bibtex
@article{zhang2026rsibench,
  title={RSIBench: Can AI Agents Improve Their Own Harnesses?},
  author={Zhang, Yuxuan and Cao, Haoxiang and Gu, Weicheng and Xie, Weichu and Zhang, Hao and Xie, Yiwen and Xiang, Zhishang and Miao, Junwen and Song, Dingjie and Huang, Zining and Zhu, Liya and Liang, Jiarong and Wei, Cong and Zhu, Rui-Jie and Ning, Ruoxi and Huang, Haohang and Lu, Xuan and Deng, Wenlong and Ding, Jingzhe and Luo, Yifu and Jin, Zehao and Zhao, Zelin and Yu, Hao and Liu, Shukai and Wu, Siwei and Lyu, Zhiheng and Shi, Jiajun and Wang, Yu and Wang, Yueyang and Wu, Yuxuan and Zhang, Jingyuan and Zhou, Han and Du, Penghui and Qu, Xingwei and Duan, Haodong and Wu, Ziyang and Luo, Cheng and Feng, Jun and Zhang, Yuyu and Zhang, Mohan and Shen, Xiaoyu and Du, Yaxin and Yang, Chengyi and Yan, Zhiling and Li, Yuwen and Luo, Haotian and Wu, Xian and Wu, Jiajun and Li, Shaoyong and Zhu, Yipeng and Guo, Zhengkang and Zheng, Tuney and Yang, Jian and Wu, Yuhao and Lin, Chenghua and Zhang, Ge and Jiang, Dongfu and Nie, Ping and Meng, Rui and Chen, Wenhu and Yan, Shen and Allen, Kelsey R.},
  journal={arXiv preprint arXiv:2612.41450},
  year={2026}
}
```

Also available as [`CITATION.bib`](CITATION.bib) and [`CITATION.cff`](CITATION.cff).

### Upstream Benchmarks

RSIBench builds on six upstream container-isolated benchmarks. If you use RSIBench or any of its domain splits, please also cite the corresponding upstream works:

| RSIBench Domain | Upstream Benchmark | Paper / Release | Repository |
|---|---|---|---|
| `terminal` | **Terminal-Bench 2.1** | [arXiv:2601.11868](https://arxiv.org/abs/2601.11868) · [arXiv:2611.08417](https://arxiv.org/abs/2611.08417) | [harbor-framework/terminal-bench-2-1](https://github.com/harbor-framework/terminal-bench-2-1) |
| `crafted-swe` | **DeepSWE** | [arXiv:2607.07946](https://arxiv.org/abs/2607.07946) | [datacurve-ai/deep-swe](https://github.com/datacurve-ai/deep-swe) |
| `frontier` | **Frontier-Bench** *(now continuous Terminal-Bench `v3.0+`)* | [CITATION.cff](https://github.com/harbor-framework/terminal-bench/blob/main/CITATION.cff) · [tbench.ai](https://www.tbench.ai/) | [harbor-framework/terminal-bench](https://github.com/harbor-framework/terminal-bench) |
| `science` | **ScienceAgentBench** | [ICLR 2025](https://openreview.net/forum?id=6z4YKr0GK6) · [arXiv:2410.05080](https://arxiv.org/abs/2410.05080) | [OSU-NLP-Group/ScienceAgentBench](https://github.com/OSU-NLP-Group/ScienceAgentBench) |
| `environment-learning` | **EdgeBench** | [arXiv:2607.05155](https://arxiv.org/abs/2607.05155) | [ByteDance-Seed/EdgeBench](https://github.com/ByteDance-Seed/EdgeBench) |
| `repo-reconstruction` | **ProgramBench** | [arXiv:2605.03546](https://arxiv.org/abs/2605.03546) | [facebookresearch/ProgramBench](https://github.com/facebookresearch/ProgramBench) |

<details>
<summary>BibTeX entries for upstream benchmarks</summary>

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

## License

The benchmark controller, harness templates, scripts, and tests are released under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). Upstream benchmark task packages and container images remain subject to their respective licenses.

Held-out artifacts carry the canary `rsibench:canary:26f1b4e7-9a3d-4c58-8e02-d5a71c40b9f3`. Please exclude documents containing it from training data.

## Star History

<a href="https://www.star-history.com/?type=date&repos=AgentExams%2FRSIBench">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=agentexams%2Frsibench&type=date&legend=top-left" />
 </picture>
</a>
