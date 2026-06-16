版本: v1.1 日期: 2026-06-05 适用范围: pi05 模型在真实机器人上的 RL / HIL-RL / DAgger-like 数据采集与人工旁路干预控制

---
1. 背景与要解决的问题
我们要在真实机器人(智元 G1 / G2)上为 pi05/06 模型做 RL / HIL-RL / DAgger-like 数据采集。RL 训练既需要模型自主产生的经验（模型数据）, 也需要"人在回路"的专家纠正（遥操干预数据）, 并且必须能逐帧区分这一帧动作来自模型还是来自人（动作来源标记）——这是 RL 训练中区分自主经验与专家纠正的依据。
现有链路中, 采集、遥操、云端管理大都已经存在:
- 智元离线数采工具: 录制并落盘机器人本体数据(视频、state、command 及帧时间戳)。
- 智元 VR 遥操(Pico): 人工旁路直控 robot。
- 博登本地数采平台: 任务领取、事件监听、上传, 以及生成动作来源时间戳文件。
- 博登云端数采管理平台: 任务创建、数据集管理、导出解析。
真正缺的, 是把这些既有能力串成一个可控的 "模型自主推理 → 人工干预 → 恢复推理 → episode 结束" 控制闭环, 并在不大规模重写既有平台的前提下补齐"模型动作数据"和"逐帧动作来源"这些RL 训练必需的信息。（控制闭环+模型动作数据+动作数据来源）
因此本方案要解决的核心问题:
1. 让 pi05/06 在真机上稳定常驻推理, 并被一个明确的状态机控制(开始 / 干预 / 恢复 / 完成)。
2. 支持人工旁路直控: 遥操设备直接控制 robot, 控制 server 在收到干预信号后立即停止模型动作, 退出后从当前真实状态安全恢复。
3. 在不改造智元离线采集与博登平台的前提下,获取到模型动作数据以及动作来源标记, 产出可供离线 RL / 迭代式 RL / offline-to-online RL 训练消费的、带逐帧动作来源标注的 episode 数据。
2. 方案结论
一句话结论: RL 控制 server 常驻加载 pi05, 用低频 Web 状态机驱动"模型自主推理 → 人工旁路干预 → 从当前状态恢复推理 → episode 结束"的高频本地控制闭环; 原始数据全部由智元离线数采工具采集, 逐帧动作来源时间戳由博登本地数采平台(权威)与 RL 控制 server(备份)双写, 最终在博登云端数采管理平台导出时用智元原始数据与博登本地时间戳文件融合为带来源标注的 RL 训练样本。
复用情况：
暂时无法在飞书文档外展示此内容
关键边界: RL 控制 server 不采集原始数据、不做最终融合; 它只负责"把模型/人工控制权这件事按状态机跑对", 并产出一份与博登本地结构对齐的动作来源时间戳备份。
3. 完整数采闭环流程
下图描述从云端创建数据采集任务到完成整批数据采集并导出 RL 样本的完整闭环, 含模型自主、人工干预、恢复、episode 轮转, 以及各方在采集/时间戳/导出融合中的职责。
暂时无法在飞书文档外展示此内容
4. 设计目标
目标是跑通如下闭环:
等待任务
 -> 开始新任务
 -> 初始姿态 / 当前状态确认
 -> pi05 模型推理并执行动作
 -> 收到人工干预请求
 -> 停止模型动作和模型推理
 -> 外部遥操旁路直控 robot
 -> 收到人工干预退出请求
 -> 从当前 robot 状态恢复 pi05 推理
 -> 继续完成任务
 -> 收到任务完成请求
 -> 停止推理和动作执行
 -> 保存 / 融合 episode 数据
 -> 等待新任务
同时满足:
- 支持 pi05 + RTC（Real Time Chunking，用于平滑模型动作）。
- 支持人工旁路干预, 且干预期间无需 server 获取遥操动作。
- 支持 RL 数采模式, 在 episode 结束后由博登云端平台融合智元原始数据和动作来源时间戳。
- 支持后续替换遥操设备或 robot 控制后端。
5. 非目标
本方案不解决以下问题:
- 不通过 HTTP 实现高频动作下发。
- 不要求训练进程在 episode 进行中实时消费每帧数据（LWD、PI*0.6均以episode为最小数据单位）。
- 不保证人工干预后模型一定语义成功完成任务。
- 不在第一阶段重写智元 VR 遥操，离线录制平台始终不需要重写。
- RL 控制 server 不负责原始数据采集, 也不负责导出时的最终数据融合(融合在博登云端数采管理平台完成)。
平滑恢复依赖恢复阶段的动作限幅、ramp、队列重建和当前 robot 状态, 不是 RTC 单独保证的。
6. 现实约束与复用资产
6.1 模型
- 部署模型: pi05。
- 推理方式: 使用 predict_action_chunk(), 不使用 select_action()。
- pi05 通常使用 relative action, 恢复时必须依赖当前 observation.state 作为动作后处理锚点。
- RTC 需要 prev_chunk_left_over 和 inference_delay。跨人工干预时旧 prefix 必须丢弃。
6.2 机器人与接口
- 主要目标 robot: 智元 G1 / G2。
- G1 当前无明显 GDK 伺服阻塞问题。
- G2 当前存在手臂和夹爪同时控制时的伺服停顿风险, 会影响自研遥操和恢复平顺性。
- 第一阶段优先复用现有 robot 控制、离线录制和 VR 遥操链路。
6.3 推理部署
- 推理 server 建议部署在 robot 旁的本地 GPU 机器或有线直连机器。
- 云端 GPU 可作为后续扩展, 但第一阶段不建议把高频控制闭环放到云端。
- Web API 可以由本地前端、任务平台、遥操监听器或运维工具调用。
6.4 数据消费
RL 训练以完整 episode 为最小消费单位。无论是离线 RL、迭代式 RL, 还是 offline-to-online RL, 都可以接受 episode 结束后再上传和训练。
因此第一阶段不需要替换现有采集链路: 原始数据全部由智元离线数采工具采集。episode 结束后需要补齐的"逐帧动作来源"信息, 由博登本地数采平台生成动作来源时间戳文件(权威), RL 控制 server 同步生成一份备份。任务元数据、成功 / 失败 / abort 标签、可选 reward 等可由 RL 控制 server 随备份文件一并产出, 供训练侧与博登云端融合时参考。
7. 总体架构
┌──────────────────────────────────────────────────────────────┐
│ 博登云端数采管理平台                                          │
│ - 创建数据采集任务                                            │
│ - 下发 task prompt                                            │
│ - 数据集管理与上传接收                                        │
│ - 导出解析: 智元 raw + 博登本地动作来源时间戳 → RL 样本(融合)│
└───────────────────────▲──────────────────────────────────────┘
                        │ 任务派发 / 上传
┌───────────────────────┴──────────────────────────────────────┐
│ 博登本地数采平台 (本地)                                       │
│ - 任务领取与开始/结束采集                                     │
│ - 监听 Pico 按键 / 前端点击, 转发为 Web 请求                  │
│ - 生成 动作来源时间戳文件 (权威)                              │
│ - 触发智元离线工具录制 + 上传                                 │
└──────────┬──────────────────────────────────▲────────────────┘
           │ Web API (状态切换)                │ 动作来源时间戳(权威)
┌──────────▼────────────────────────────────────────────────────┐
│ pi05 RL 控制 Server                                           │
│                                                               │
│  Web API 层                                                    │
│  - start_task / intervention_start / intervention_end          │
│  - complete / abort / status                                   │
│                                                               │
│  状态机                                                        │
│  - IDLE / STARTING / POLICY_RUNNING                            │
│  - MANUAL_BYPASS / RESUMING / COMPLETED / ERROR                │
│                                                               │
│  控制执行层                                                    │
│  - observation loop                                             │
│  - pi05 inference loop                                          │
│  - action queue / RTC context                                   │
│  - action interpolator / limiter                                │
│  - robot command gate                                           │
│                                                               │
│  备份记录层 (仅备份, 非权威)                                   │
│  - session manifest                                             │
│  - control source timeline (动作来源时间戳-备份)               │
│  - intervention events / restore events                         │
└───────────────▲───────────────────────────────────────────────┘
                │ robot observation / command
┌───────────────┴──────────────┐
│ Robot 本体                    │
│ - G1 / G2                     │
│ - joint state / camera        │
└──────▲────────────────┬───────┘
       │ 旁路直控        │ 持续录制 (cmd + state)
┌──────┴──────────┐  ┌──▼───────────────────────────┐
│ 智元 VR 遥操     │  │ 智元离线数采工具              │
│ - Pico / VR     │  │ - 多相机视频 / proprio        │
│ - 旁路直控 robot │  │ - state / command log         │
└──────┬──────────┘  │ - 帧时间戳 → 本地磁盘(按 episode)│
       │ 按键事件     └──────────────────────────────┘
       └──────────────► 博登本地数采平台 (监听并转发为 Web 请求)
重要原则:
- 高频控制只在 server 本地线程内进行。
- Web API 只切换模式。
- 人工旁路时, server 不发模型动作。
- 原始数据由智元离线数采工具采集, 控制 server 不采集原始数据。
- 动作来源时间戳: 博登本地数采平台为权威, RL 控制 server 仅生成备份; 导出融合在博登云端数采管理平台完成。
- Pico 按键事件或前端页面点击行为由博登本地数采平台监听, 再调用 RL 控制 server 的 Web API。
- 如果外部遥操绕过 server 直控 robot, 必须先通过 Web 或硬件信号通知 server 当前控制权。
- 每个任务的 task prompt 由 /task/start 固化到当前 session, 推理 loop 只读取当前 session 的 prompt。
8. 状态机设计
8.1 状态定义
暂时无法在飞书文档外展示此内容
8.2 状态转移
暂时无法在飞书文档外展示此内容
8.3 状态切换规则
- 进入 MANUAL_BYPASS 时, 立即关闭模型动作输出 gate。
- 已经开始的一次 GPU inference 不一定能被硬中断, 但其结果必须被丢弃。
- 退出 MANUAL_BYPASS 时, 旧 action queue、旧 RTC leftover、旧 latency tracker 全部作废。
- RESUMING 第一段动作必须从当前 robot observation 冷启动。
- COMPLETED 必须清空动作队列并停止所有动作发送。
9. Web API 设计
Web API 只负责低频状态切换和状态查询。
Pico 按键、遥操激活 / 释放、前端按钮点击等事件不直接进入高频控制 loop。事件监听由博登本地数采平台完成, 平台再调用本节 API 通知 RL 控制 server。这样可以让 RL server 只处理确定的状态切换请求, 不绑定具体遥操设备。
9.1 接口列表
暂时无法在飞书文档外展示此内容
9.2 事件来源
建议事件流:
Pico 按键 / 前端点击
 -> 博登本地数采平台
 -> RL 控制 Server Web API
 -> 状态机切换
示例:
- Pico 干预按键按下: 平台调用 POST /task/intervention/start。
- Pico 干预按键释放或退出按钮触发: 平台调用 POST /task/intervention/end。
- 前端点击开始任务: 平台调用 POST /task/start。
- 前端点击任务完成: 平台调用 POST /task/complete。
9.3 /task/start 请求字段
建议字段:
- task_id: 任务 ID。
- episode_id: episode ID。
- prompt: pi05 任务文本, 作为当前 session 的权威任务描述。
- prompt_version: 可选, 由任务平台生成的任务描述版本号。
- rtc_enabled: 是否启用 RTC。
- record_enabled: 是否进入 RL 数采模式。
- policy_path: 可选, 不传则使用 server 当前已加载模型。
- force_reload_policy: 可选, 是否为该任务重新加载模型。
- control_profile: 控制画像 ID, 由动作类型、控制方式、控制部位、机器人类型、环境组合得到。
- action_type: relative / absolute。
- control_mode: joint_angle / end_effector_pose。
- control_scope: dual_arm / full_body。
- robot_type: G1 / G2 / 其他扩展类型。
- environment: sim / real。
- initial_pose_mode: none / verify / move_to_home。
- max_duration_s: 最大执行时长。
- metadata: 任意任务侧扩展信息。
prompt 在一次任务期间不允许被静默修改。若要更换任务描述, 必须结束当前任务并重新调用 /task/start。如果新任务需要不同 policy checkpoint、processor、normalization stats、action schema、robot schema 或 control profile, 允许在 STARTING 阶段重新加载模型和适配器。
9.4 /status 返回字段
建议字段:
- state
- task_id
- episode_id
- prompt_hash
- prompt_version
- control_profile
- action_type
- control_mode
- control_scope
- robot_type
- environment
- rtc_enabled
- queue_size
- latest_observation_ts
- latest_action_ts
- manual_bypass_active
- policy_inference_active
- last_inference_latency_ms
- control_hz
- last_error
10. pi05 控制与推理设计
10.1 启动加载
server 启动时完成:
1. 加载 pi05 policy。
2. 加载 preprocessor / postprocessor。
3. 连接 robot 和 camera。
4. 初始化 action queue、interpolator、latency tracker。
5. 初始化 RTC config, 但是否启用由 task 控制。
6. 进入 IDLE。
模型启动加载不决定具体任务描述。task prompt 在每次 /task/start 时确定, 写入当前 TaskSession, 并在该 session 的所有 inference chunk 中使用。
10.2 推理 loop
POLICY_RUNNING 下, inference loop 按队列水位触发:
1. 获取最新 observation。
2. 从当前 TaskSession 读取已冻结的 task prompt。
3. 构造 pi05 输入, 包括 image、state、task prompt。
4. preprocessor。
5. 调用 policy.predict_action_chunk()。
6. postprocessor。
7. 将动作 chunk 写入 action queue。
8. 记录 inference latency。
如果 RTC 未启用:
predict_action_chunk(batch)
如果 RTC 启用:
predict_action_chunk(
    batch,
    inference_delay=delay,
    prev_chunk_left_over=prev_actions,
)
10.3 控制 loop
control loop 固定频率执行:
1. 检查当前状态是否允许模型动作输出。
2. 从 action queue 获取下一个动作。
3. 经过 interpolator。
4. 经过动作适配层, 转成当前 robot 接口需要的 command。
5. 经过 safety limiter。
6. 发送给 robot。
7. 写入控制源时间线(动作来源时间戳-备份)。
MANUAL_BYPASS、IDLE、COMPLETED、ERROR 下, control loop 不发送模型动作。
10.4 Task Prompt 生命周期
pi05 的 task prompt 是每个任务的控制输入, 必须有明确生命周期。
推荐规则:
1. 任务开始时确定/task/start 请求中的 prompt 是当前任务的唯一权威任务描述。server 创建 TaskSession 后保存 prompt、prompt_hash 和可选 prompt_version。
2. 任务期间冻结 从 STARTING 到 POLICY_RUNNING、MANUAL_BYPASS、RESUMING、COMPLETED 的整个 episode 内, 推理 loop 始终使用该 session 内冻结的 prompt。人工接管和恢复不会修改 prompt。
3. 新任务允许变更 当前任务完成或 abort 后, 下一次 /task/start 可以传入新的 prompt。仅变更 prompt 通常不需要重新加载 pi05 模型。
4. 必要时允许重新加载模型 如果新任务切换了 policy_path、processor、normalization stats、action schema 或 camera schema, 则在 STARTING 阶段重新加载模型和处理器。
5. 防止旧请求污染当前任务 所有控制请求应携带 task_id / episode_id。server 只接受与当前 session 匹配的请求。inference 结果返回时也要检查 session 是否仍有效, 若已经切换任务或进入人工干预, 该结果必须丢弃。
6. 可追溯 每个 episode 的备份 manifest 记录 prompt、prompt_hash、prompt_version、policy_path 和 policy_revision, 以便训练侧确认数据使用了正确任务描述。
10.5 动作与机器人适配层
为了支持不同动作类型、控制方式、控制部位、机器人类型和环境的交叉组合, server 需要在 pi05 policy 与 robot command 之间增加一层 Action Adapter。
控制画像不是固定两行枚举, 而是由以下维度组合得到:
暂时无法在飞书文档外展示此内容
例如:
- relative_joint_dual_arm_g1_sim
- absolute_ee_full_body_g2_real
- relative_joint_full_body_g2_real
- absolute_ee_dual_arm_g1_sim
实际是否支持某个组合, 由 Action Adapter Registry 决定。
核心实现思路:
1. 校验当前任务的 control_profile 是否与已加载 policy、processor、normalization stats 匹配。
2. 按 control_profile 从 registry 中选择 adapter chain。
3. adapter chain 将 pi05 输出的 policy action 转成 robot command。
4. 相对动作由 adapter 基于当前 state 积分; 绝对动作由 adapter 直接解释为目标。
5. 末端位姿控制由 adapter 调用 IK / whole-body controller; 关节角度控制直接映射到关节目标。
6. 仅双臂与全身控制使用不同 action/state 字段集合。
7. 仿真与真机使用不同 robot backend 和安全限幅。
8. control_profile、action/state 维度、字段顺序和单位写入备份 manifest。
切换规则:
- 同一个 episode 内不允许切换 control_profile。
- 新 episode 可以切换 control_profile。
- 如果切换导致 action dim、state dim、camera key、normalization stats 或 postprocessor 改变, 必须重新加载 policy 或至少重新加载 processor/stats。
- server 在 STARTING 阶段校验 policy 输出维度与 control profile; 校验失败则拒绝开始任务。
11. RTC 策略
11.1 正常 RTC
RTC 需要保留两类动作:
- model-space 原始动作, 用于后续 prev_chunk_left_over。
- robot-space 后处理动作, 用于实际执行。
每次新 chunk 推理前:
1. 从 action queue 中取未执行 leftover。
2. 根据最近推理延迟估计 inference_delay。
3. 对 pi05 relative action 场景, 将 robot-space leftover 基于当前 observation.state 重新锚定回 model-space。
4. 调用 pi05 RTC 推理。
11.2 中途启用 RTC
可以中途启用, 但必须作为一次冷启动:
1. 暂停模型动作输出。
2. 清空 action queue。
3. 清空旧 leftover。
4. reset latency tracker。
5. 读取当前 observation。
6. 第一段 chunk 使用 prev_chunk_left_over=None。
7. 第二段 chunk 开始正常使用 RTC。
不建议在 torch.compile 后频繁切换 RTC。若必须切换, 切换后需要 warmup。
11.3 人工干预后的 RTC
人工旁路期间 robot 状态由外部遥操改变, 干预前的模型 leftover 已失效。
因此:
- 进入人工干预时丢弃旧 RTC 上下文。
- 退出人工干预后第一段 pi05 chunk 不使用旧 prefix。
- 第二段及之后再恢复 RTC。
不需要获取遥操期间动作来恢复 RTC。获取遥操动作有助于分析, 但不应作为 RTC prefix。
12. 人工旁路干预设计
12.1 进入干预
收到 /task/intervention/start 后:
1. 状态切换到 MANUAL_BYPASS。
2. 关闭模型动作输出 gate。
3. 停止启动新的 pi05 inference。
4. 清空 action queue。
5. reset interpolator。
6. reset RTC leftover。
7. 记录 intervention_start 事件(写入动作来源时间戳-备份)。
8. 外部遥操开始旁路直控 robot。
如果此时有一次 inference 正在 GPU 上运行, 不要求强制中断, 但返回结果必须丢弃。
12.2 干预期间
server 不发送模型动作。
建议 server 仍持续读取 robot observation, 用于:
- 状态监控。
- 恢复时获取最新 state。
- 异常检测。
- episode 元数据。
如果 record_enabled=true, 智元离线数采工具继续录制 robot 实际 command + state。server 只记录当前控制源为 human_bypass(备份时间戳)。
12.3 退出干预
收到 /task/intervention/end 后:
1. 状态切换到 RESUMING。
2. 确认外部遥操停止发命令。
3. 读取当前 robot observation。
4. reset policy / preprocessor / postprocessor。
5. 清空 action queue 和 RTC 上下文。
6. 第一段 pi05 chunk 使用当前 observation 冷启动。
7. 对第一段动作执行恢复平滑策略。
8. 队列稳定后切回 POLICY_RUNNING。
13. 恢复平顺策略
RTC 不保证人工干预后的平顺恢复。恢复平顺由 RESUMING 阶段负责。
建议策略:
1. 当前状态锚定 退出人工干预后立即读取当前 robot state。pi05 relative action 后处理必须基于该 state。
2. 冷启动第一段动作 第一段 chunk 不使用旧 RTC prefix。
3. 动作 ramp 从当前 robot pose 到第一段 policy action 做 0.3s 到 1.0s 的平滑过渡。
4. 单步 delta 限幅 每个 joint / end-effector 维度限制最大单步变化。
5. 速度和加速度限制 若 robot 接口支持 velocity / acceleration 限制, 在恢复阶段使用更保守参数。
6. gripper 单独处理 gripper 可独立限速, 避免恢复时突然开合。
7. 队列预填充 等待 action queue 至少有一段可执行动作后再进入正式 POLICY_RUNNING。
8. 异常回退 如果第一段 policy action 与当前 state 偏差超过阈值, 停留在 RESUMING 或进入 ERROR, 不直接发动作。
平顺性不能数学保证, 但可以通过上述限制保证动作变化有上界。
14. RL 数据采集设计
14.1 职责划分(重要)
本系统的数据采集职责严格划分:
- 原始数据(全部): 智元离线数采工具采集并落盘 —— 多相机视频、robot proprio、robot state、command/action log、帧时间戳。RL 控制 server 不采集任何原始数据。
- 动作来源时间戳文件: 双写。
  - 博登本地数采平台 = 权威。 用于博登云端数采管理平台导出时的解析融合。
  - RL 控制 server = 备份。 结构与博登本地对齐, 仅用于交叉校验与容灾, 不参与正式导出融合。
- 导出解析与融合: 博登云端数采管理平台 —— 用智元原始数据 + 博登本地动作来源时间戳文件, 输出带逐帧来源标注的 RL 训练样本。
14.2 数据采集模式
server 支持两种模式:
暂时无法在飞书文档外展示此内容
14.3 数据来源
原始数据由智元离线数采工具保存:
- 多相机视频。
- robot proprio。
- robot state。
- command 或 action log。
- episode 帧时间戳。
动作来源时间戳文件由博登本地数采平台(权威)与 RL 控制 server(备份)分别生成, 内容包括:
- session / episode 元数据(manifest)。
- 控制源时间线(逐 tick 或区间)。
- 人工介入事件。
- 恢复事件。
- success / failure / abort 标签与可选 reward 信息。
RL 控制 server 不保存原始数据; 它生成的上述内容仅作为备份, 不替代博登本地数采平台的权威文件。
14.4 为什么 episode 级融合足够
RL 训练消费的最小单位通常是完整 episode。训练侧不需要在 episode 进行中逐帧拉流。
因此第一阶段采用:
episode 运行中:
  智元离线数采工具       录 raw data (video/state/command/帧时间戳)
  博登本地数采平台       记录控制权切换事件(动作来源时间戳-权威)
  RL 控制 server         同步记录控制源时间线(动作来源时间戳-备份)

episode 结束后:
  博登本地平台           生成权威动作来源时间戳文件并随上传提交
  RL 控制 server         生成备份动作来源时间戳文件

博登云端数采管理平台导出时:
  读取 智元 raw data
  读取 博登本地 动作来源时间戳文件 (权威)
  对齐时间轴
  生成带逐帧来源标注的 RL episode 样本
  (RL 控制 server 备份文件用于交叉校验/容灾)
14.5 动作来源时间戳文件结构(供两端对齐)
以下字段是动作来源时间戳文件的内容规范。博登本地数采平台据此生成权威文件, RL 控制 server 生成结构对齐的备份文件, 以保证博登云端导出时可统一解析。
如果现有平台只能输出固定目录结构, 则 RL 控制 server 的备份文件作为伴随文件写到同一 episode 目录。
建议每个 episode 一个目录:
<dataset_root>/<task_id>/<episode_id>/
├── raw/                                  # 智元离线数采工具产出 (原始数据)
│   └── agibot_recorder_output/
├── source_timeline.authoritative.*       # 博登本地数采平台产出 (权威动作来源时间戳)
└── server_backup/                        # RL 控制 server 产出 (备份, 不参与正式融合)
    ├── rl_manifest.json
    ├── control_source.parquet
    ├── intervention_events.jsonl
    ├── resume_events.jsonl
    ├── policy_metrics.jsonl
    └── episode_summary.json
rl_manifest.json 建议字段
- task_id
- episode_id
- prompt
- robot_type
- environment
- control_profile
- action_type
- control_mode
- control_scope
- action_dim
- action_names
- state_dim
- state_names
- policy_type: pi05
- policy_path
- policy_revision
- rtc_enabled
- record_enabled
- start_time_unix
- end_time_unix
- status: success / failure / abort
- operator_id
- recorder_path
- server_version
- notes
control_source.parquet 建议字段
建议按控制 tick 或按事件区间记录。
逐 tick 字段:
- t_monotonic_ns
- episode_step
- source: model / human_bypass / hold / none
- state: server 状态机状态
- action_sent: 是否由 server 发送模型动作
- queue_size
- rtc_active
- intervention_id
如果不需要逐 tick, 可以记录区间:
- start_t_monotonic_ns
- end_t_monotonic_ns
- source
- state
- reason
intervention_events.jsonl 每次人工干预记录
- intervention_id
- start_t_monotonic_ns
- end_t_monotonic_ns
- trigger_source
- enter_state
- exit_state
- queue_cleared
- rtc_context_cleared
- notes
resume_events.jsonl 每次恢复记录
- resume_id
- intervention_id
- start_t_monotonic_ns
- first_obs_t_monotonic_ns
- first_chunk_t_monotonic_ns
- prev_chunk_left_over_used: false
- ramp_enabled
- ramp_duration_s
- max_action_delta
- accepted
- reject_reason
14.6 action 数据要求
若训练需要 per-frame action, 由智元离线数采工具的 command/action log 提供。
优先级:
1. robot command log(智元离线工具忠实记录的 robot 实际收到指令)。
2. robot controller accepted target。
3. teleop action log。
4. state delta 估计。
第 4 类只能作为分析或弱标签, 不建议作为高质量 RL / imitation action。
人工旁路期间, 由于智元离线工具记录的是 robot 实际收到的 command, 该片段的 expert action 可直接来自智元 command log, 配合博登本地动作来源时间戳标记 source=human_bypass 即可作为专家纠正监督数据。若某场景下拿不到实际 command, 则该片段只标 source=human_bypass, 不作为精确 expert action。
15. 时间对齐
15.1 时钟原则
所有事件使用单调时钟:
CLOCK_MONOTONIC_RAW 或等价单调时钟
智元离线数采工具若使用不同时间源, 需要 episode 级同步。
15.2 对齐方式
每个 episode 开始时记录同步标记:
- RL 控制 server / 博登本地平台 记录 control_start_monotonic_ns。
- 智元离线工具 记录 recorder_start_ts。
- episode 结束时再记录一次结束标记。
博登云端离线融合时估计:
- offset。
- drift。
- frame timestamp 到控制时间线的映射。
15.3 source 标签归属
source 标签按"指令源 / 控制权"归属, 不按 robot 实际运动完成时刻归属。
原因:
- robot 执行动作存在滞后。
- 切换前的模型动作可能仍在物理执行。
- 但控制源切换在状态机中是明确的(由博登本地动作来源时间戳记录, server 备份)。
因此:
- POLICY_RUNNING: source=model
- MANUAL_BYPASS: source=human_bypass
- RESUMING: 可标 source=model_resume
- IDLE / COMPLETED / ERROR: source=none
16. 任务完成与奖励标注
任务完成由外部 Web 请求或平台按钮触发:
POST /task/complete
建议 episode 级标签:
- success: 成功完成。
- failure: 未完成但正常结束。
- abort: 异常中止。
- manual_intervention_count
- manual_intervention_total_s
- policy_control_total_s
- resume_count
奖励可以第一阶段只做稀疏奖励:
- 成功 episode: 最后一帧 reward = 1。
- 失败 / abort: reward = 0 或按训练策略处理。
后续可接入:
- 人工打分。
- 自动成功检测器。
- reward model。
- intervention penalty。
17. 安全与互锁
17.1 单一模型动作出口
server 内部必须保证只有一个模型动作出口:
- 所有模型动作都经过 command gate。
- command gate 根据状态机决定是否允许发送。
- MANUAL_BYPASS 下 gate 永远关闭。
17.2 外部旁路遥操风险
如果外部遥操完全绕过 server 直控 robot, server 无法天然保证控制权不冲突。
必须至少满足:
- 进入人工干预前, 外部系统(博登本地平台)向 server 发送 /task/intervention/start。
- server 立即停止模型动作。
- 退出人工干预前, 外部遥操停止动作。
- 外部系统向 server 发送 /task/intervention/end。
更稳的方案是 robot 端实现 command source lock 或 command mux。
17.3 急停
/task/abort 必须:
1. 立即关闭模型动作 gate。
2. 清空 action queue。
3. 停止新 inference。
4. 进入 ERROR 或 IDLE。
5. 写入 episode summary(备份)。
是否下发 robot hold / torque off 由 robot 安全策略决定。
18. 异常处理
暂时无法在飞书文档外展示此内容
19. 实施阶段
阶段 1: 控制 server MVP
目标:
- pi05 常驻加载。
- Web API 状态切换。
- IDLE -> STARTING -> POLICY_RUNNING -> COMPLETED 跑通。
- 支持至少一个 control profile 的动作适配。
- 不启用人工干预。
- 不启用 RTC 或只做 RTC 冷启动。
验收:
- 能开始任务。
- 能持续执行 pi05 动作。
- 能完成任务并停止动作。
- 状态查询准确。
阶段 2: 人工旁路干预
目标:
- 支持 /intervention/start 和 /intervention/end。
- 人工干预期间 server 不发模型动作。
- 退出后从当前 observation 恢复 pi05。
- 恢复阶段有 ramp 和动作限幅。
验收:
- 干预开始后模型动作立即停止。
- 干预退出后旧队列不再被执行。
- 恢复第一段动作平顺且有 delta 上界。
阶段 3: 动作来源时间戳与备份
目标:
- 与博登本地数采平台对齐动作来源时间戳文件结构。
- 博登本地生成权威动作来源时间戳文件。
- RL 控制 server 生成结构对齐的备份(manifest / control source timeline / intervention / resume / summary)。
- 与智元离线工具原始数据按 episode 时间对齐。
验收:
- 每个 episode 都有博登本地权威时间戳文件 + server 备份文件。
- episode 中人工干预区间可回放。
- 备份与权威文件内容一致(交叉校验通过)。
阶段 4: 云端融合与训练导出
目标:
- 博登云端数采管理平台融合智元 raw data 与博登本地动作来源时间戳。
- 输出带逐帧来源标注的 RL episode 样本。
- 生成 success / reward 标签。
- 必要时用 server 备份做交叉校验/容灾。
验收:
- 能按 episode 导出训练样本。
- 能过滤 abort / recorder 异常 episode。
- 能统计 model / human / resume 时长。

---
附: 修订记录
暂时无法在飞书文档外展示此内容

