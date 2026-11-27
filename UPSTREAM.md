# 来源与版本

Lilac Agent 将此前交付的 AscendC Agentic RL 实现整理为单仓库部署版本。Python 包名继续使用 `uni_agent` 和 `verl`，避免改变已经验证的入口。

| 组件 | 来源 / 基线 |
|---|---|
| Uni-Agent | `https://github.com/verl-project/uni-agent`；上游基线 `2a9ce23`，本地既有集成提交 `5c2371d`、`c167d5e0bacda8f5599aa5c18da585ba6f82c4ad` |
| verl | `https://github.com/verl-project/verl`；`2bc6ac46043e31855cea194236ff7548c91817c8`，加已验证的 VeOmni/offload、位置编码队列及 vLLM 端口修改 |
| Polar（外部依赖） | `https://github.com/BryanChen408/ProRL-Agent-Server`；`e57fa7022c61045065cfb49a3cc3d48df1022f3a` |
| KernelGen（外部数据） | `https://gitcode.com/Ascend/ascendc-kernelgen-data`；`902a00e7c9492c15f4f8378017b57674fe6e8573` |

本仓库保留 Uni-Agent 祖先提交，把配套 `verl/` 作为普通源码目录纳入首版提交，包含其 LICENSE、版权和修改后的源码；这样只 clone 本仓库即可得到实际使用的后端。原开发仓库及其 verl Git 状态保持原样，未重置历史。

原 verl 的可选 `recipe` 子模块不用于本 AscendC 入口，未包含在源码目录中；其基线引用为 `verl-project/verl-recipe@e7f889574b8301cc0f0fc1d57c6d67f31ffeb689`。如使用这些额外 recipe，单独获取对应源码。

上游 GitHub Actions 工作流归档于 `.github/upstream-workflows/`，部署 NPU、发布镜像等需站点专用配置，未在这个新私仓自动启用。原 Uni-Agent README 保留在 `README.upstream.md`。

实际原生判题证据位于 `docs/ascendc/evidence/acceptance.json`；控制器恢复记录和源码包恢复记录也在同目录。后者描述原交付包的逐文件核验，首版仓库的 README、来源说明、工作流归档和 verl 打包布局是发布整理变更。
