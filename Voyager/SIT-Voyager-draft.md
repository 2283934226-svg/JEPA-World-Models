# Voyager 合作意向草稿｜未提交

申请联系人、职位、工作邮箱及机构人数统计范围待与导师确认。此稿不含个人联系方式。

研究方向为 Robotics。学校为 Shanghai Institute of Technology (SIT)。柔性机械与智能设备研究所暂译为 Institute of Flexible Machinery and Intelligent Equipment，提交前可按研究所正式署名调整。

## Technical challenge

Can GPT-Ada propose a stable grasp for an unfamiliar object when every grasp in our library fails? We seek Voyager access to GPT-Ada and the real-time robotics API for fast, safe pick-and-place with an AGIBOT X2 Ultra, OmniHand 3 and Orbbec Gemini 335L RGB-D camera.

In 120 MuJoCo scenes across eight shapes, our adapted Fast-JEPA model selected a successful grasp in 59. In 33 scenes, all six candidates failed. In 28 others, the model missed a viable grasp. These are simulation results only.

We would test whether GPT-Ada can use visual observations and contact feedback to propose new approach angles and finger configurations. We would compare proposal quality and action selection separately against fixed, PPO and JEPA baselines, measuring stable placement, slip, collisions, latency and cycle time. We would validate plans in simulation before supervised hardware trials with independent motion limits.

## 与导师讨论

- 研究所或学校是否已登记意向，是否有 OpenAI 工作区或 API 组织管理员负责协调？
- 由谁代表团队登记，谁负责技术沟通？是否可以对外披露上述仿真数据？
- 如需向 OpenAI 咨询，可询问以下问题。

If our research group has already registered interest in Voyager, can we update the primary contact or provide new results for the same project? If we are declined, can the same group request reconsideration later, and is there a waiting period?

[官方组织申请说明](https://help.openai.com/en/articles/20001760-requesting-access-to-voyager-for-your-organization) · [意向登记表](https://openai.com/zh-Hans-CN/form/voyager/)
