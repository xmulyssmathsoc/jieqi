# 对手着法推断模型的冻结运行包

`backend.xz` 是 24 局初筛和 64 局开发确认中运行的同一个静态 Linux ELF。包装器在分析和主搜索中复用这个进程、同一个搜索线程及 16 MiB 哈希表。被吃身份的似然系数从 `inference/result.json` 读取。双方都加载官方 `abjchess-20261127.nnue`，候选按 `.cache/action-belief/bin/` 内的同名链接打开该文件。`referee.xz` 包含确认赛使用的裁判动态库。[运行时指纹](runtime.sha256) · [主机与程序库](host.json) · [主机文件指纹](host-runtime.sha256)

## 在新检出中恢复

从仓库根目录运行以下命令。恢复脚本验证归档，下载并校验官方固定版本的对手和神经网络，装入候选程序及裁判库，最后校验 20 个参与对局及事后审计的文件。已有官方 ZIP 时可用 `bash artifacts/action-belief/restore.sh --archive /path/to/AB-JChess-20261127.zip` 离线恢复。[发行版本及来源](../../opponent/release.json)

```bash
bash artifacts/action-belief/restore.sh
printf 'uci\nisready\nquit\n' | ./inference/engine
```

原开发主机是 AMD EPYC 9V45，GCC 14.2.0，Python 3.12.14。引擎静态链接，目标编译参数包含 `-march=native -mtune=native`，需要兼容该 CPU 的 Linux x86-64。运行只需 Python 标准库、Bash、可读取裁判 `.so` 的 glibc、libstdc++、libgcc_s 和 libm。Python 扩展与操作系统文件的主机指纹用于复现原主机；在该主机上可运行 `sha256sum --check artifacts/action-belief/host-runtime.sha256`。[候选源代码](corresponding-source.tar.gz)

## 独立评测

先由赛事负责人确定种子、输出目录及并发度。以下命令用 100 对新发牌换色，每方单线程、16 MiB 哈希、每手 50 毫秒。默认同时只进行一局。`formal.py` 复用开发确认赛中的观测器，在棋谱上记录引擎原有的后验诊断，不改变走法、时限或模型。可以用 `--jobs` 调整同时进行的局数，赛前应固定该值。

```bash
: "${SEED:?set SEED to the precommitted seed}"
: "${OUT:?set OUT to the new match directory}"
sha256sum --check artifacts/action-belief/runtime.sha256
python3 inference/formal.py --candidate inference/engine \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --movetime 50 --hash 16 --pairs 100 --jobs 1 --seed "$SEED" --out "$OUT"
python3 arena/audit.py "$OUT" > "$OUT/audit.log"
python3 arena/timing.py "$OUT" > "$OUT/timing.json"
python3 research/summarize.py "$OUT" > "$OUT/paired.json"
python3 inference/triggers.py "$OUT"
```

## 对应源代码与许可

`corresponding-source.tar.gz` 包含准确对应的 48 个引擎文件，包括原始作者、GPLv3、MIT 许可及上游构建脚本，另附上游根许可、第三方声明、此次修改的补丁生成器和构建说明。逐文件核验使用上游提交 `26ed809bed760f112455f17126983ed5bf1e51bc`，向其 `abjchess` 目录应用 `inference/patch.py` 后，所得文件与归档一致。归档自身的 `BUILD.md` 提供离线重新编译命令。用相同硬件、工具链与路径最有利于复现二进制；恢复上面压缩的 ELF 能直接取得实战字节。裁判源代码的 MIT 许可和构建脚本在仓库 `arena/`。[引擎补丁](../../inference/patch.py) · [裁判源码](../../arena/referee) · [裁判许可](../../arena/referee/LICENSE)
