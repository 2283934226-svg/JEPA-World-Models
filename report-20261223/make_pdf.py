import cairo, gi
gi.require_version('Pango', '1.0'); gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango as P, PangoCairo as PC
from pathlib import Path

d = Path(__file__).resolve().parent
s = cairo.PDFSurface(str(d / 'OmniHand3-JEPA-20261223.pdf'), 595, 842)
c = cairo.Context(s)
s.set_metadata(cairo.PDF_METADATA_TITLE, 'OmniHand 3 + Fast-JEPA 实验日报 2026-12-23')
navy='112E46'; ink='1A354A'; teal='00766E'; muted='4B6477'; red='B34A2A'
pale='E8F6F3'; line='DBE6EB'; white='FFFFFF'


def color(h):
    c.set_source_rgb(*[int(h[i:i+2], 16) / 255 for i in (0, 2, 4)])


def rect(x, y, w, h, col):
    color(col); c.rectangle(x, y, w, h); c.fill()


def t(x, y, v, sz=10.5, col=ink, b=False, w=510, center=False):
    l = PC.create_layout(c)
    desc = P.FontDescription('Noto Sans CJK SC')
    desc.set_absolute_size(sz * 1024)
    if b:
        desc.set_weight(P.Weight.BOLD)
    l.set_font_description(desc)
    l.set_width(int(w * 1024))
    l.set_wrap(P.WrapMode.WORD_CHAR)
    l.set_spacing(3 * 1024)
    if center:
        l.set_alignment(P.Alignment.CENTER)
    l.set_text(str(v), -1)
    color(col); c.move_to(x, y); PC.show_layout(c, l)
    return l.get_pixel_size()[1]


def page(i, name, title, subtitle):
    if i > 1:
        c.show_page()
    rect(0, 0, 595, 6, teal)
    t(40, 26, 'OMNIHAND 3   /   FAST-JEPA   /   GEMINI 335L', 9, teal, True)
    t(420, 26, '2026.12.23', 9, muted, True, 130, True)
    rect(40, 49, 515, 1, line)
    t(40, 63, name, 10, teal, True)
    t(40, 85, title, 20, navy, True)
    t(40, 124, subtitle, 10.2, muted)
    rect(40, 792, 515, 1, line)
    t(40, 802, '灵巧抓放研究   /   2026-12-23 实验与真机联调日报', 8.4, muted)
    t(507, 802, f'{i:02} / 05', 9, teal, True)


def h(y, v):
    t(40, y, v, 13, navy, True)


def box(y, head, body, H=84):
    rect(40, y, 515, H, pale); rect(40, y, 3, H, teal)
    t(54, y + 8, head, 11.2, teal, True)
    t(54, y + 30, body, 10.1, ink, False, 485)


def measure(v, sz, w):
    l = PC.create_layout(c)
    desc = P.FontDescription('Noto Sans CJK SC')
    desc.set_absolute_size(sz * 1024)
    l.set_font_description(desc)
    l.set_width(int(w * 1024))
    l.set_wrap(P.WrapMode.WORD_CHAR)
    l.set_spacing(3 * 1024)
    l.set_text(str(v), -1)
    return l.get_pixel_size()[1]


def table(y, widths, rows, ht=27, sz=9.6):
    for j, row in enumerate(rows):
        x = 40
        rect(x, y, sum(widths), ht, navy if not j else ('F1F5F7' if j % 2 else white))
        for i, (v, w) in enumerate(zip(row, widths)):
            hh = measure(v, sz, w - 6)
            ty = y + max((ht - hh) / 2, 2)
            t(x + 3, ty, v, sz,
              white if not j else (teal if i == 0 else ink), not i or not j, w - 6, True)
            x += w
        y += ht
    rect(40, y, sum(widths), .7, line)
    return y


def note(y, text):
    t(40, y, text, 9.0, muted)


# ---------- Page 1 ----------
page(1, '01    今日结论', 'OmniHand 3 + Fast-JEPA 日报', '2026-12-23 · 双专家 VLA 结构、未见物体泛化、335L 与真手联调、握持测试')
rect(40, 150, 515, 132, navy)
t(56, 162, '三条链路今天在真机上接通，握持动作完成。', 14.5, white, True)
t(56, 190, '335L 相机能锁定盒子；Fast-JEPA 能按观测选抓法；OmniHand 3 能闭合-保持-放下。'
           '困难集中在手侧 USB 稳定性与手/盒对齐。', 10.3, 'E0F1F2', False, 480)
t(56, 232, '今日成功记录：21:58 完成一次完整抓-提-放 —— 200mA 停止（峰值 224mA，PIP 0.847），'
           '保持 3s 后提起并放回（拿起前竖立、放下后平躺）；335L 记录盒子位置为负值：'
           'XYZ = (-81.5, -166.9, 831.0) mm。', 9.8, 'CFE7E4', False, 482)
h(300, '今天的数字')
table(330, [230, 285], [
    ['双筷抓放 V11 front（15 场景）', '严格成功 3/15；搬运并放置 5/15'],
    ['未见直径泛化（Fast-JEPA）', 'top-1 命中 9/16 = 56.3%（随机 10%）'],
    ['335L 盒子锁定', '得分 0.98 · 深度 831 mm · 54×78 mm'],
    ['真手 21:58 完整抓-提-放', '200mA 停止 · 峰值 224mA · 保持 3s · 提起并放回'],
    ['真手 22:34 最后握持测试', '435mA 停止 · 保持 3s · 慢速放下完成'],
])
note(510, '双筷与泛化结果来自 MuJoCo；335L 与真手为实机。抓取成功判据沿用 V8：重叠≤0.5mm、滑移≤6mm、落点≤33mm。')

# ---------- Page 2 ----------
page(2, '02    双筷 V10 / V11', '抓持判据修正与放置高度修正',
     'V9 全部严格失败的原因是一条判据 bug；V10 修 bug，V11 修放置')
box(150, 'V10：筷间接触按「内部接触」处理',
    'V9 把两根筷子之间的挤压接触误判为外部支撑，front 组 external_support 几乎满值。V10 将筷间接触'
    '计为抓取组合内部：计入承重、不计外部支撑、不计穿透、不计手指对向。', 84)
box(246, 'V11：drop_bias = 8 mm',
    '把放置高度降低 8 mm，改善 landed=False（筷子不落地）。代价是穿透超限从 6 升到 7。', 66)
h(350, '同场景 15 组测试（seed 93600）')
table(380, [190, 100, 115, 100], [
    ['方案', '严格成功', '搬运并放置', '穿透超限'],
    ['V9 front（旧参数，修正判据后）', '1/15', '3/15', '5/15'],
    ['V10 front（判据修正）', '2/15', '3/15', '6/15'],
    ['V11 front（+drop_bias 8mm）', '3/15', '5/15', '7/15'],
])
note(505, '严格成功= V8 判据全部满足；搬运并放置= both_carry≥880ms 且 both_placed。结果来自 MuJoCo。')

# ---------- Page 3 ----------
page(3, '03    泛化与双专家结构', 'Fast-JEPA 未见直径泛化 + VLA 双专家结构',
     '训练 {50,62,72}mm，测试没见过的 {56,68}mm；并在 MuJoCo 搭出第 20 页的双专家结构')
h(150, '未见物体泛化（Fast-JEPA 世界模型）')
table(178, [120, 120, 110, 165], [
    ['直径', '训练/测试', 'passed 率', 'top-1 命中'],
    ['50 mm', '训练', '29%', '—'],
    ['56 mm', '未见过', '41%', '4/8 = 50%'],
    ['62 mm', '训练', '54%', '—'],
    ['68 mm', '未见过', '48%', '5/8 = 63%'],
    ['72 mm', '训练', '45%', '—'],
])
note(350, '训练直径 top-1 17/24 = 71%；未见直径合计 9/16 = 56.3%；随机基线 10%。'
         '400 条数据 = 5 直径 × 8 场景 × 10 个库动作。')
h(410, '双专家 VLA 结构（omnihand-vla/）')
table(438, [150, 365], [
    ['general_model.py', '通用模型（规划）· 脚本化占位，可换 π1/GPT-Ada'],
    ['fast_jepa_predictor.py', 'JEPA 预测器 · FastWorldModel，预测 risk 头 + 未来状态'],
    ['near_field_vla.py', '近场 VLA（执行）· 现有动作库占位，可换 π1/GR00T'],
    ['coordinator.py', '五状态机：RECEIVED/APPROACH/FINE_CONTACT/FIRST_MISS/REPLAN'],
    ['controller.py / sim.py', '安全层（限位/停止）· MuJoCo 环境封装（复用 jepa-v11）'],
])
note(600, 'MuJoCo 演示：双筷协调器 5/12 成功 vs JEPA top-1 单次 3/12；单筷 0/12（动作库是为双筷优化的）。'
         'FastWorldModel 训练 180 条（单/双筷），top-1 7/12。')

# ---------- Page 4 ----------
page(4, '04    真机联调', 'Gemini 335L + OmniHand 3',
     '相机读到 RGB-D、手读到 10 路关节，最后完成握持-保持-放下测试')
h(150, 'Gemini 335L 相机')
table(178, [170, 345], [
    ['彩色流', '1280×720 @30fps（MJPG 解码）'],
    ['深度流', '848×480 @30fps（Y16，单位 mm）'],
    ['内参', '彩色 fx=fy=611.5；深度 fx=fy=408.2（开流后读取）'],
    ['盒子锁定', '模板匹配得分 0.98；深度 831mm；尺寸 54×78mm'],
    ['稳定性', '18 帧 100% 锁定；深度 std 0.5mm；姿态鲁棒性测试通过'],
])
h(368, 'OmniHand 3（O10 右手）')
table(396, [170, 345], [
    ['连接', 'RS485 /dev/ttyACM0，460800 baud，device_id=1'],
    ['规格', '10 主动 + 6 被动；SN AHB6RUUKX2601160446；软件 1.2.1.0'],
    ['关节', '与仿真 10 路执行器顺序一致（thumb_roll/abad/mcp、index/middle/ring/pinky）'],
    ['动作测试', 'OPEN↔CLOSED 往返通过（偏差 ≤0.023 rad）；限位裁剪已验证'],
    ['控制接口', 'set_all_active_joint_angles（弧度）；mix_control_by_pt（位置+电流 mA）'],
], ht=32)
h(600, '握持实验记录（真机）')
table(628, [150, 365], [
    ['21:58 抓-提-放', '200mA 停止（峰值 224mA，PIP 0.847）→ 保持 3s → 提起 → 放回；放下后盒子由竖变平'],
    ['22:34 最后测试', 'box 竖放，140 步闭合到 435mA 停止加力 → 保持 3s（435→184mA）→ 慢速张开'],
    ['位置记录', '21:37 锁定 XYZ = (-81.5, -166.9, 831.0) mm（负值）；21:51 后 (+331.3, +1.7, 690.0) mm'],
    ['边界', '手指触觉传感器读数为 0；掌心触觉可读（约 190–300g）'],
], ht=30)

# ---------- Page 5 ----------
page(5, '05    问题与下一步', '已知问题、边界与下一步计划',
     '今天达成了可复现的真机握持；仍有多类问题待解')
h(150, '已知问题')
table(178, [140, 375], [
    ['手侧 USB 复位', '闭合电流 >约 480mA 时 STM32 虚拟串口断开（dmesg 只有 disconnect）'],
    ['触觉', '5 指触觉读数为 0，只有掌心有读数（单位 g）'],
    ['手/盒对齐', '手由人手举着，每次相对位置不同；未接 X2 机械臂'],
    ['模型输入', '真实相对位置超出仿真训练范围（±5.5mm），被裁剪'],
])
h(330, '下一步')
t(40, 356, '1. 先把 USB 换口/换线或改走 CAN/RS485，解决 480mA 掉线（最优先）。\n'
       '2. 接 X2 Ultra 机械臂，把手的位姿变成可控，替代人手对齐。\n'
       '3. ChArUco 标定相机→机器人坐标，用真实相对位置喂 Fast-JEPA。\n'
       '4. 采集真实手部交互数据，补训相对位置/物体形状的泛化。', 10.2, ink, False, 500)
h(468, '今日产出文件')
table(496, [220, 295], [
    ['jepa-v10/ · jepa-v11/', '双筷判据修正与落地修正实验'],
    ['omnihand-vla/', '双专家结构、Fast-JEPA、335L、真手控制与测试脚本'],
    ['gen.jsonl · vla_train.jsonl', '泛化数据（400 条）与双专家训练数据（180 条）'],
    ['OmniHand3-JEPA-20261223.pdf', '本报告'],
])
note(600, '所有结果：双筷/泛化来自 MuJoCo；335L 与真手为实机。真机操作均带限位与电流停止。')

s.finish()
print('wrote', d / 'OmniHand3-JEPA-20261223.pdf')
