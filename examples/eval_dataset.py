"""内置评估集：12 篇技术文档 + 10 个标注问题，可直接跑出基线指标。"""
from rag_playbook.evaluation import EvalCase

DOCS = {
    "agent-permission": "Agent 工具调用前必须校验调用方权限，敏感工具需要单独授权，越权调用直接拒绝并记录审计日志。",
    "agent-ratelimit": "令牌桶限流按调用方独立计数，桶容量决定突发上限，补充速率决定长期配额。",
    "rag-chunking": "文档切片要保留段落完整性，超长段落用滑窗切分并保留重叠，避免关键句被截断。",
    "rag-hybrid": "混合召回结合 BM25 关键词检索与向量语义检索，用 RRF 融合两路排名，兼顾精确匹配与语义相似。",
    "rag-citation": "引用溯源给每个片段编号，回答中标注来源编号，用户可以核查结论出处。",
    "sse-streaming": "SSE 是服务器向浏览器单向推送的流式协议，适合大模型逐字输出，前端用 EventSource 接收。",
    "jwt-auth": "JWT 无状态鉴权把用户信息签进令牌，服务端验签即可识别身份，不需要保存会话。",
    "docker-deploy": "Docker Compose 用一个配置文件编排前后端与数据库服务，一条命令完成整套系统部署。",
    "kafka-stream": "Kafka 作为实时数据管道承接高吞吐事件流，Flink 消费后做窗口聚合计算指标。",
    "vue-router": "Vue Router 路由守卫在页面跳转前检查登录状态，未登录用户重定向到登录页。",
    "echarts-viz": "ECharts 指标卡展示核心数值与环比变化，趋势图呈现时间序列，排行榜突出 TopN。",
    "mysql-index": "MySQL 联合索引遵循最左前缀原则，查询条件要按索引列顺序组织才能命中索引。",
}

CASES = [
    EvalCase("Agent 调用工具前怎么控制权限？", frozenset({"agent-permission"})),
    EvalCase("限流的令牌桶是怎么工作的？", frozenset({"agent-ratelimit"})),
    EvalCase("文档切片时如何避免语义断裂？", frozenset({"rag-chunking"})),
    EvalCase("BM25 和向量检索怎么融合？", frozenset({"rag-hybrid"})),
    EvalCase("回答的引用来源怎么标注？", frozenset({"rag-citation"})),
    EvalCase("大模型流式输出用什么协议推送？", frozenset({"sse-streaming"})),
    EvalCase("无状态登录鉴权怎么实现？", frozenset({"jwt-auth"})),
    EvalCase("整套系统怎么一键部署？", frozenset({"docker-deploy"})),
    EvalCase("实时事件流用什么做窗口聚合？", frozenset({"kafka-stream"})),
    EvalCase("未登录访问页面怎么拦截？", frozenset({"vue-router"})),
]
