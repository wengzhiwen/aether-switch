# MCP 控制

每台主机运行自己的 AetherSwitch MCP。agent 分别连接两台机器的入口，资源选择和生命周期始终在目标主机执行。MCP 与 CLI 共用控制器，不接管模型推理 API，也不增加模式内部的 systemd supervisor。

支持 stdio 和 Streamable HTTP，采用官方 Python MCP SDK。stdio 适用于本机或通过 SSH 启动；HTTP 适用于远程客户端。HTTP 使用独立管理凭据，与各模型服务的 API key 分开。

## 显式准备可选环境

在项目根目录准备一次依赖：

```bash
uv venv .local/mcp/.venv --python 3.12
uv pip install --python .local/mcp/.venv/bin/python -r requirements-mcp.txt
```

版本固定在 `requirements-mcp.txt`。CLI 使用系统 Python 和标准库，正常查询、切换不会安装 MCP 或模型依赖。`.local/` 和凭据始终由 Git 忽略。

## stdio

在项目根目录运行：

```bash
.local/mcp/.venv/bin/python -B -m server_manager.mcp_server --transport stdio
```

客户端需要配置此解释器、上述参数和项目工作目录。远程使用 stdio 时，让 SSH 在目标机器的项目目录执行同一命令。协议走标准输入输出；生命周期进度和日志不会混入协议输出。

stdio 使用启动它的操作员身份，具备控制权限。它不监听网络端口。每个客户端可以启动自己的 MCP 进程，所有进程仍受共用的 GPU、实例及端口锁约束。

客户端可能过滤会话环境。环境缺失时，中控只识别当前 UID 已有的 runtime 目录和用户总线，供 systemd 查询及一次性操作 worker 使用；显式配置的环境值优先。目标机器仍需已有可用的用户 systemd 管理器，MCP 不会创建它或修改 linger。

## HTTP 凭据与权限

准备一个操作员所有、权限为 `0600` 的 JSON 文件。可只配置需要的权限；每个值必须是独立生成的 32–512 字符随机 bearer token。以下只是占位格式：

```json
{
  "read": "REPLACE_WITH_UNIQUE_RANDOM_READ_TOKEN_32_PLUS_CHARS",
  "control": "REPLACE_WITH_UNIQUE_RANDOM_CONTROL_TOKEN_32_PLUS_CHARS",
  "force": "REPLACE_WITH_UNIQUE_RANDOM_FORCE_TOKEN_32_PLUS_CHARS"
}
```

权限逐级包含：

| 凭据 | 允许的操作 |
| --- | --- |
| `read` | 查询 GPU、模式、状态、切换预览、操作结果及有限日志 |
| `control` | 上述查询，以及切换、正常停止和重启 |
| `force` | 上述操作，以及立即强停 |

客户端为每次 HTTP 请求携带 `Authorization: Bearer <token>`。服务拒绝重复或无效的鉴权头，不从 URL 接收凭据。修改凭据文件后重启 MCP 入口；这不会自行选择或恢复 GPU 模式。

## 本机 HTTP 与远程 HTTPS

本机测试或通过受控反向代理提供 HTTPS 时，后端默认只监听 loopback：

```bash
.local/mcp/.venv/bin/python -B -m server_manager.mcp_server \
  --transport streamable-http \
  --token-file .local/mcp/tokens.json \
  --host 127.0.0.1 --port 8765
```

MCP endpoint 为 `/mcp`。直接绑定非 loopback 地址时必须提供 TLS 证书、私钥和明确的 Host 白名单，例如：

```bash
.local/mcp/.venv/bin/python -B -m server_manager.mcp_server \
  --transport streamable-http \
  --token-file .local/mcp/tokens.json \
  --host 0.0.0.0 --port 8765 \
  --tls-cert .local/mcp/server.crt \
  --tls-key .local/mcp/server.key \
  --allow-host gpu.example.com:8765 \
  --allow-origin https://gpu.example.com:8765
```

替换示例域名并使用客户端信任的证书。经反向代理访问 loopback 后端时，也要把客户端实际使用的 Host 和 Origin 加入白名单；代理保留鉴权和 Host，不依赖转发头绕过检查。未携带 Origin 的原生客户端可以连接；携带了 Origin 就必须与白名单匹配。服务启动不会修改 DNS、防火墙、证书或开机策略。

## 给 agent 的工具

| 工具 | 用途 |
| --- | --- |
| `gpus` | GPU 别名、UUID、显存及实例占用 |
| `list` | 已部署配方与支持的 GPU 集合，可按选择过滤 |
| `status` | 实例健康、接受请求、忙碌状态及操作进度 |
| `plan_switch` | 预检目标，列出整个旧组合的停止范围和状态指纹 |
| `switch` / `restart` | 提交切换或显式重载 |
| `stop` / `force_stop` | 停止明确选中的实例；多卡实例整体退出 |
| `operations` / `operation` | 查询最近操作或指定 `operation_id` |
| `logs` | 读取实例日志末尾，限制行数和字节数 |

推荐调用流程：

1. 用 `gpus` 和 `list` 找到已准备的 GPU 组合。
2. 调用 `plan_switch`，检查 `preflight.passed`、受影响实例与 GPU 集合。
3. 把返回的 `fingerprint` 作为 `plan_fingerprint`，连同唯一 `idempotency_key` 提交 `switch`。实际状态改变时，条件执行会拒绝旧计划。
4. 保存返回的 `operation_id`，调用 `operation` 直到终结，再读取实例状态。

`restart` 的预览需设置 `restart=true`，因为健康的同一绑定在普通切换时会保留。`--gpus`/工具参数只能选择配方声明的组合；GPU 多并不意味着所有模型都能以任意方式分卡。

## 长操作、重试和中断

变更请求返回持久化操作编号，由独立的一次性 worker 执行。客户端断开后可重新查询，不需要保持一次模型加载时长的 HTTP 请求。

相同幂等键、相同请求返回原操作；相同键配不同请求会被拒绝。失败或中断的操作也保留原编号，不会因再次提交自动重跑。操作状态结合 boot ID、PID 和进程启动身份判断；意外退出显示中断，需要检查实际实例状态后再决定下一步。断电、用户会话整体结束等外部事件不保证执行完成，重启后也不会恢复模型或重放操作。

预检失败保留正在运行的实例。开始切换后，重叠旧组合会完整停止；目标失败只清理本次能确认归属的实例，不重启旧组合。其他 GPU 上的实例继续运行。

MCP 输出筛选后的控制状态，不返回整个机器配置、模式配置或适配器原始诊断。日志是应用生成的文本；工具限制在实例的日志内，最多 200 行、32 KiB，并遮盖管理 token。应用仍应避免把自身凭据写入日志。

## 验证范围

标准库测试不需要 MCP 依赖。安装可选依赖后，完整测试同时检查真实 SDK 的 stdio/HTTP 消息、鉴权、权限和操作重试。GPU 组合测试使用临时夹具，不等同于实际模型加载、推理或多模型同时运行的性能验收。参见 [测试范围](testing.md) 和 [GPU 分配迁移](gpu-allocation.md)。

协议依据：[MCP 传输规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)、[官方 Python SDK](https://py.sdk.modelcontextprotocol.io/)。
