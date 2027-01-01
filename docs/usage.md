# 在 Windows 上使用 Coder393

[文档索引](README.md) · [编译后端](../engine/README.md) · [模型与校验](models.md) · [测试与复核](validation.md)

在[免编译包](windows.md)的解压目录或已构建的仓库根目录运行以下命令。免编译包使用自带的 Python，将命令开头的 `python` 换成 `.\python\python.exe` 即可。首次使用请先[校验两份模型](models.md)。默认服务只监听本机，一个请求槽，窗口为 131,072 个词元，输入、聊天模板与输出共用这个额度。

## 启动与停止

当前候选版支持 [1、2 或 4 槽](concurrency.md)。例如 `.\start-spellbreak.cmd --slots 2 --context 131072`。参数 `--context` 是所有槽的总窗口。可用 `--reasoning-effort low|medium|high|xhigh` 改变聊天的默认推理强度。单次请求可传 `reasoning_effort`。已发布的 v1.0.2 不含并发扩展。

在第一个窗口检查文件并启动服务。项目默认使用 nerkyor 原版。

```powershell
.\start.cmd --check
.\start.cmd
```

选择 Xtopia 合并版时，改用下面两条命令。免编译包也可双击 `start-spellbreak.cmd`。

```powershell
.\start.cmd --spellbreak --check
.\start.cmd --spellbreak
```

合并版与原版的分词器及最终输出权重一致。为启用中文草稿候选优化，`--spellbreak` 在加载时仅在内存中覆盖 `general.name`，磁盘上的 GGUF 保持不变。客户端看到的模型 ID 为 `Coder393-Spellbreak`。

启动日志中的 `b390-profile match=1 auto=1` 表示已匹配 B390 自动策略。等待服务就绪后，在另一个窗口运行中文问答检查，预期答案为 `96`，结束原因为 `stop`。若改过窗口，请把命令中的 131072 也改为实际值。

```powershell
python -X utf8 -B scripts/smoke.py --expect-context 131072
```

停服或切换配置时，在第一个窗口按一次 Ctrl+C，等待退出。启动器最多等待 120 秒。再次按 Ctrl+C 会强制结束，可能中断缓存写入。

## 接入客户端

推荐使用聊天接口，尤其是要求严格格式的问答。处理号码、金额等结构化结果时，检查停止原因并验证整段内容符合格式。v1.0.0 的[长文复查](benchmark.md)发现直接按第一个控制标记截断可能丢掉答案。

OpenAI 兼容客户端的 API 基址填 `http://127.0.0.1:8093/v1`。如需填写模型名，可通过下面的请求读取实际 ID。不要在基址后重复添加 `/v1`。

```powershell
$api = 'http://127.0.0.1:8093/v1'
$model = (Invoke-RestMethod "$api/models").data[0].id
$body = @{
    model = $model
    messages = @(@{ role = 'user'; content = '请计算 12 乘以 8，只输出结果的阿拉伯数字。' })
    temperature = 0
    max_tokens = 384
    cache_prompt = $true
    stream = $false
} | ConvertTo-Json -Depth 6
$reply = Invoke-RestMethod -Method Post -Uri "$api/chat/completions" -ContentType 'application/json; charset=utf-8' -Body $body
$reply.choices[0].message.content
$reply.timings | Select-Object cache_n, prompt_n, prompt_ms, predicted_per_second
```

## 温度与采样

**省略 `temperature` 时，配套主模型的实际默认值是 1.0。** 启动器保留主模型 GGUF 中的 `general.sampling.temp`。客户端或请求显式传入的值优先。启动参数 `--spec-draft-sampling greedy` 只决定草稿模型如何提议候选，主模型独立采样。

| 请求设置 | 实际效果 |
|---|---|
| 省略或传 `1.0` | 使用配套主模型的默认采样温度。适合希望保留变化的续写 |
| 传 `0` | 贪心选择当前最高分词元，减少采样波动，便于复测。代码和中文原文复用、中文候选校准、单行补全保护可以在满足各自条件时生效 |
| 传其他正值，例如 `0.6` | 按请求温度采样，仍可使用常规 DFlash2。上述依赖零温度的策略不触发 |

上面的算术示例、服务检查和基准请求都显式指定了 0。温度为 0 仍可能因计算精度或执行路径不同而出现输出差异。要查看当前服务默认值，可在 PowerShell 中运行以下命令。客户端若自动填入温度，请以实际发出的请求为准。

```powershell
(Invoke-RestMethod http://127.0.0.1:8093/props).default_generation_settings.params.temperature
```

## 单行补全

在 B390 自动配置下，原生 `/completion` 请求使用字符串提示、温度 0 和换行停止串时，两版都会把 `<|start|>` 加入停止串，防止正文后出现角色标记。EOS、EOT 和请求原有的停止串仍然有效。

| 配置 | 如何处理消息结束标记 `<|eom|>` |
|---|---|
| 原版 | 沿用 v1.0.1 规则，整次单行补全都屏蔽该标记，避免答案前进入新一轮消息 |
| Spellbreak | v1.0.2 起只在可见正文出现前屏蔽该标记。正文开始后，若模型选中它，服务就正常结束，避免强制续写导致重复指令 |

启动器仅在 `--spellbreak` 下为服务设置 `CODER_B390_LINE_EOM=1`。前导空白和隐藏控制标记不算正文。服务按主模型已确认的词元判断，草稿提议本身不会提前结束输出。

以下为最小示例，在已启动的服务上执行。

```powershell
$body = @{ prompt = '1+1='; temperature = 0; n_predict = 16; stop = @("`n") } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8093/completion' -ContentType 'application/json; charset=utf-8' -Body $body
$r.content
$r.generation_settings.stop
```

聊天、OpenAI 兼容补全、多行生成、非零温度、后端采样、显式语法约束、概率查询、词元偏置和忽略 EOS 的请求保留原行为。启用特殊标记输出，或在提示、停止串或保留词元中指定上述两个标记之一，服务也不会自动调整。需要原始控制标记时，可传 `"preserved_tokens":["<|start|>"]`。使用 `python -X utf8 -B scripts/check_lines.py` 检查边界条件和非流式结果。该修复不保证任意答案的语义或格式正确。

## 切换参数

| 命令 | 使用场景 |
|---|---|
| `.\start.cmd --version` 或 `.\start.cmd --help` | 查看项目版本或支持的选项 |
| `.\start.cmd --dry-run` | 预览启动命令和策略变量，无需模型 |
| `.\start.cmd --spellbreak --dry-run` | 预览合并版模型路径、兼容参数及单行结束规则开关 |
| `.\start.cmd --model ".\models\target.gguf" --draft ".\models\draft.gguf"` | 使用自己的模型路径。含空格的路径加引号 |
| `.\start.cmd --server ".\runtime\llama-server.exe"` | 指定使用本项目补丁构建的服务程序，运行库应在同一目录 |
| `.\start.cmd --context 32768 --port 8100` | 缩小窗口并改端口。客户端与检查脚本也要改用 8100 |
| `.\start.cmd --trace` | 查看草稿验证、候选选择与复用过程。只用非敏感样本排错 |

可选窗口为 `8192`、`16384`、`32768`、`65536` 和 `131072`。内存紧张时先退出其他模型服务，试用 `--context 32768` 或 `--context 8192`。Windows 低内存通知会触发警告并提高检查频率。可用物理内存低于 256 MiB 时，启动器会停止推理。

## 让长对话复用缓存

保留同一服务进程。每次发送完整消息历史，把稳定的系统提示、工具定义和原文放在前面，追加上一轮回复和新问题。改变早期消息、模板或时间戳可能使公共前缀缩短。

比较两次请求的 `timings`。`cache_n` 是复用词元数，`prompt_n` 是新处理的输入词元数，`prompt_ms` 是处理输入的毫秒数。`predicted_per_second` 只衡量生成阶段。追问即使生成速度相同，也可能因少处理输入而更快返回。

默认内存提示缓存为 1,024 MiB，保留 6 个上下文检查点。从 v1.1.0-rc.5 开始，可以用 `--cache-ram 512` 调低闲置会话的缓存额度，保留原有上下文窗口。旧会话可能更早被淘汰。需要进一步减少活动槽占用时，减小 `--context`。

当多个会话轮换使用同一服务时，rc.6 会在内存提示缓存紧张时尝试压缩长历史的检查点。保留提示和草稿模型的原始精度。只在同一缓存条目内查找相同的字节片段，恢复时再展开。压缩不足时仍会淘汰旧条目。这个额度不包含权重、活动 KV 或临时工作区。使用磁盘缓存时不启用这项压缩。见[单路和并发对照](../benchmarks/b390-parallel/rc6/README.md)。

若要跨进程复用长前缀，可显式指定私有磁盘目录。请为不同主模型分开指定目录，例如原版使用下面的路径，合并版使用 `prompt-cache\spellbreak`。多槽运行库会在该目录下按槽数、总窗口及[注意力计算方式](concurrency.md)建立子目录。首次切换新版多槽计算时，原来的磁盘缓存会保留，新的子目录需要重新积累缓存。

```powershell
.\start.cmd --disk-cache "$env:LOCALAPPDATA\Coder393\prompt-cache\original"
```

磁盘提示缓存上限为 4,096 MiB，至少 4,096 个词元才考虑保存，读取也要求能复用足够多的词元。重启后仍需加载模型并发送完整历史。缓存可能含可还原的输入内容，请勿上传或共享。

## 常见问题

| 现象 | 优先检查 |
|---|---|
| `Missing file`、`Invalid GGUF header` | 运行 `.\start.cmd --dry-run` 核对路径。`--check` 检查服务程序、八个运行库和模型文件头。要核对完整 SHA-256，请按[模型说明](models.md)运行校验脚本 |
| 提示模型与 Spellbreak 选项不符 | 使用合并版时，即便通过 `--model` 指定路径也需加 `--spellbreak`。使用原版时去掉该选项。两份主模型大小相同，请核对 SHA-256 |
| 端口占用或连接失败 | 先确认之前的服务是否已退出。默认端口用 `Invoke-RestMethod http://127.0.0.1:8093/health` 检查。更换端口后可用 `python -X utf8 -B scripts/smoke.py --port 8100` 复核 |
| 出现 `B390 profile mismatch` | 检查日志中的 `b390-check`，核对显卡、模型组合和服务程序路径。若混用了其他版本的 DLL，请[重新解压整个 ZIP](windows.md)到新目录，或按[构建指南](../engine/README.md)重新生成整套运行库 |
| 回复被截断 | 查看 `finish_reason`。若为 `length`，检查请求的 `max_tokens` 和剩余窗口，缩短输入或增加可用输出预算 |
