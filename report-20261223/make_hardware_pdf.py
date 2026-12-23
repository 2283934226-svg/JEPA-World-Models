import cairo, gi
gi.require_version('Pango', '1.0'); gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango as P, PangoCairo as PC
from pathlib import Path

d = Path(__file__).resolve().parent
s = cairo.PDFSurface(str(d / 'OmniHand3-Hardware-Plan-20261223.pdf'), 595, 842)
c = cairo.Context(s)
s.set_metadata(cairo.PDF_METADATA_TITLE, 'OmniHand 3 抓放研究 硬件采购建议 2026-12-23')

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
    t(40, 802, '硬件采购建议   /   2026-12-23', 8.4, muted)
    t(507, 802, f'{i:02} / 03', 9, teal, True)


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


def table(y, widths, rows, ht=34, sz=9.3):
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
    t(40, y, text, 8.8, muted)


# ---------- Page 1 ----------
page(1, '01    采购建议', 'OmniHand 3 抓放研究 · 硬件采购建议',
     '2026-12-23 · 基于今日实测瓶颈：USB 400–500mA 复位 / 指触觉为 0 / 手由人举对位 / 遮挡检测失效 / 算力与存储不足')
rect(40, 148, 515, 96, navy)
t(56, 158, '若 X2 Ultra 与 OmniHand 3 已有：先买三样。', 14, white, True)
t(56, 186, '① CAN FD 适配器（治 USB 复位） ② GPU 工作站 + 存储（治算力/存储） '
           '③ 第二台相机（治遮挡与相对定位）；再配急停与腕部力/触觉。', 10.2, 'E0F1F2', False, 482)
t(56, 214, '若 X2 Ultra 未购：它是最大单项——公开采购价约 18 万元/台。', 9.8, 'CFE7E4', False, 482)
h(268, 'P0：必需（按优先级）')
table(298, [86, 150, 165, 114], [
    ['CAN FD / USB-CAN 适配器', 'ZLG USBCANFD-200U（SDK 支持 create_hand_by_zlgcan）',
     '替代 STM32 虚拟串口；解决 400–500mA 复位', '¥2,300–2,450'],
    ['24V 稳定电源 + 屏蔽/磁环', '24V ≥10A 工业电源、屏蔽线、共地',
     '官方要求 24V 稳定；供电波动加重通信复位', '¥300–800（已有可省）'],
    ['GPU 工作站', 'RTX 4090 24GB / 5090 32GB 级整机，64–128GB 内存',
     '今天全程 CPU；训练/数据采集/回放', '¥25k–45k（估算）'],
    ['大容量存储', '2–4TB NVMe + 4–8TB HDD/NAS',
     '曾因存储不足删过 Cube 数据；真机视频/轨迹占空间', '¥1.5k–5k'],
    ['X2 Ultra 机械臂（若未购）', '智元灵犀 X2 Ultra',
     '今天手由人举，相对位置不可控是失败主因', '公开采购价约 ¥180,000/台'],
    ['安全件', '硬件急停（切 24V）、围栏/光幕、防撞垫、UPS',
     '真机握持/搬运必需', '¥1k–5k'],
    ['腕部转接法兰 + 手部支架', 'X2 腕 ↔ OmniHand 3 转接板、桌面固定架',
     '未接 X2；标定/测试也需要固定', '¥500–2k'],
], ht=36, sz=9.2)
note(590, 'USB 复位是今天的最大时间杀手（混控/提高阈值/快慢速都试过）；换通信链路是最直接的根治方向。')

# ---------- Page 2 ----------
page(2, '02    建议与可选', 'P1 强烈建议 · P2 可选 · 最小采购单',
     '在 P0 之外，按“对当前瓶颈的改善”排序')
h(150, 'P1：强烈建议')
table(178, [96, 150, 150, 119], [
    ['第二台相机（腕部/第三视角）', '再一台 Gemini 335L（约 ¥3,103）或腕部近距 RealSense D405',
     '手挡盒子 → 检测失效；eye-in-hand + 遮挡兜底', '¥3k–4k'],
    ['腕部 6 轴力/力矩传感器', '坤维 / 宇立 / ATI / Robotiq 等',
     '直接量夹持力、滑移；替代只看电流猜力', '¥6k–30k'],
    ['数显推拉力计（0–50N）+ 工装', '常规数显推拉力计 + 标定夹具',
     '建 电流↔夹持力↔可提重量 曲线', '¥300–1k'],
    ['指尖触觉模块', '先联系智元确认坏件/配置/保修，再更换',
     '今天 5 指触觉恒为 0（掌心正常）', '智元报价'],
    ['备件：OmniHand 3 / 指尖', '按预算',
     '真机反复测试易磨损', '视报价'],
], ht=36, sz=9.2)
h(412, 'P2：可选')
t(40, 438, '• Jetson Orin AGX 64GB（约 ¥15k–20k 估算）：上机部署/边缘推理；先在桌面工作站跑可缓买。\n'
      '• 标准化测试物体集（形状/重量/摩擦）、标定工装、遮光/照明、千兆交换机与线缆。', 9.8, ink, False, 505)
h(508, '预算紧时：最小采购单（约 ¥9k–13k，不含 GPU 与 X2）')
table(536, [380, 135], [
    ['USBCANFD-200U + 24V/10A 电源/磁环 + 带供电 USB3 hub', '¥3.1k'],
    ['第二台 Gemini 335L', '¥3.1k'],
    ['推拉力计 + 标定工装', '¥0.5k'],
    ['急停 + 简单防护', '¥1–3k'],
    ['2TB NVMe', '¥1–1.5k'],
], ht=30, sz=9.2)
note(700, '先解决“掉线”，再解决“判得准/抓得稳”，最后补“算力与整臂”。')

# ---------- Page 3 ----------
page(3, '03    依据', '为什么买这些：瓶颈 → 硬件；价格来源',
     '今天实测的 5 个瓶颈，每一条都对应到采购项')
h(150, '瓶颈 → 硬件 对应关系')
table(178, [124, 176, 175, 40], [
    ['USB 400–500mA 复位', '手侧 STM32 虚拟串口复位（dmesg 只有 disconnect）',
     'CAN FD 适配器 / 隔离 USB-RS485 + 稳定 24V + 屏蔽', ''],
    ['指触觉恒为 0', '5 指 0，仅掌心 73→267g',
     '指尖触觉模块（保修/更换）+ 腕部力传感 + 推拉力计', ''],
    ['手/盒相对位置不可控', '人手拿/固定架；模型输入被裁 ±5.5mm',
     'X2 Ultra 整臂 + 转接法兰；ChArUco 标定', ''],
    ['遮挡时检测失效', '手挡住盒子，模板匹配失败',
     '第二台相机（腕部）+ 双模板/视觉停力', ''],
    ['算力/存储不足', '仅 CPU（torch 2.7.1+cpu）；曾删 Cube 数据',
     'GPU 工作站 + 2–4TB NVMe / NAS', ''],
], ht=40, sz=9.3)
h(400, '建议购买顺序')
t(40, 426, '1) 第 1 周：CAN FD 适配器 + 24V 电源/屏蔽线 → 先解决掉线，复测 800mA 级握持。\n'
      '2) 第 2 周：第二台相机 + 推拉力计 + 急停 → 抓稳/判准/安全。\n'
      '3) 第 3 周起：GPU 工作站 + 存储 → Fast-JEPA/VLA 训练与真机数据采集。\n'
      '4) 最后：X2 Ultra 整臂 + 转接法兰（若未购）→ 自主对位/搬运。', 9.9, ink, False, 505)
h(530, '价格来源（2026-12-23 查询，含税，以实际为准）')
t(40, 556, '• X2 Ultra：智元灵犀 X2 旗舰版（X2 Ultra）¥180,000/台 — 成都市技师学院采购中标公告（2026-08-29）\n'
      '  ggzyjy.sc.gov.cn/jyxx/002002/002002003/20260829/8a69cea4a042169a01a0428eacd252ab.html\n'
      '• USBCANFD-200U：¥2,437.91（立创商城）、¥2,300（立创）、¥2,280（京东工品汇）\n'
      '• Gemini 335L：¥3,103.18（DigiKey 中国，含 13% 增值税）\n'
      '• 其余为市场估算（GPU 工作站、传感器、安全件、转接件等），以供应商报价为准。', 9.3, muted, False, 505)
note(720, '最优先两件：CAN FD 适配器（掉线是最大时间杀手）+ GPU 工作站/存储（算力与存储都不够）。')

s.finish()
print('wrote', d / 'OmniHand3-Hardware-Plan-20261223.pdf')
