import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# 1. 字体设置（自动适配系统中常见中文字体，避免中文显示为方块）
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei',
    'SimHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

# 2. 颜色规范（保持与教学风格配色一致）
C_BG = '#F7F9FC'          # 浅色画布背景
C_BLUE = '#1F6FA5'        # 环境模块主色
C_BLUE_BG = '#EBF3FA'     # 环境子卡片底色
C_TEAL = '#2A9D8F'        # 智能体模块辅色
C_TEAL_BG = '#EAF6F4'     # 智能体子卡片底色
C_AMBER = '#E09F3E'       # TD更新模块强调色
C_AMBER_BG = '#FDF6EC'    # TD子卡片底色
C_SLATE = '#4A5568'       # 评估模块深灰蓝
C_CLIFF = '#E05A47'       # 悬崖警示色
C_START = '#52B788'       # 起点绿色
C_GOAL = '#F4A261'        # 终点金橙色
C_TEXT = '#1E293B'        # 主文字深色
C_MUTED = '#64748B'       # 次要说明文字
C_ARROW = '#334155'       # 连线箭头色

fig, ax = plt.subplots(figsize=(16, 9.2), dpi=300)
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 9.2)
ax.axis('off')


def draw_card(x, y, w, h, title=None, header_color=None, bg_color='#FFFFFF',
              border_color='#CBD5E1', lw=1.4, radius=0.12, header_h=0.44, title_size=10.5):
    """绘制带可选标题栏的圆角卡片"""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=bg_color, edgecolor=border_color, linewidth=lw, zorder=2
    )
    ax.add_patch(card)
    if title and header_color:
        header = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=header_color, edgecolor='none', zorder=3
        )
        ax.add_patch(header)
        rect_fix = patches.Rectangle(
            (x, y + h - header_h), w, radius,
            facecolor=header_color, edgecolor='none', zorder=3
        )
        ax.add_patch(rect_fix)
        ax.text(
            x + w / 2, y + h - header_h / 2, title,
            color='white', fontsize=title_size, fontweight='bold',
            ha='center', va='center', zorder=4
        )


def draw_arrow(p1, p2, label=None, label_pos=0.5, offset=(0, 0),
               rad=0.0, ls='-', color=C_ARROW, lw=1.6, fontsize=8.2):
    """绘制带标注的连接箭头"""
    arrow = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle='-|>,head_length=6.5,head_width=4',
        linestyle=ls, color=color, linewidth=lw, zorder=6
    )
    ax.add_patch(arrow)
    if label:
        mx = p1[0] + (p2[0] - p1[0]) * label_pos + offset[0]
        my = p1[1] + (p2[1] - p1[1]) * label_pos + offset[1]
        ax.text(
            mx, my, label, color=C_TEXT, fontsize=fontsize, fontweight='bold',
            ha='center', va='center', linespacing=1.25, zorder=7,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#CBD5E1', lw=0.75)
        )


# ==========================================
# 顶部主副标题
# ==========================================
ax.text(8.0, 8.82, "CliffWalking 环境下 Sarsa 与 Q-learning 控制架构流程图",
        fontsize=15, fontweight='bold', color=C_TEXT, ha='center', va='center')
ax.text(8.0, 8.46, "Sarsa (On-Policy) & Q-learning (Off-Policy) Control Architecture for CliffWalking",
        fontsize=9.5, color=C_MUTED, ha='center', va='center')

# ==========================================
# 左侧模块：环境模块 (CliffWalking 4x12)
# ==========================================
draw_card(0.40, 0.45, 4.35, 7.65,
          title="环境模块：CliffWalking (4×12)",
          header_color=C_BLUE, border_color=C_BLUE, lw=1.6, header_h=0.44, title_size=10.5)

# 4x12 网格可视化
gx, gy = 0.65, 5.72
rows, cols = 4, 12
cw, ch = 0.32, 0.35
for r in range(rows):
    for c in range(cols):
        cx = gx + c * cw
        cy = gy + (rows - 1 - r) * ch
        cell_color = '#FFFFFF'
        txt = ''
        txt_color = C_TEXT
        if r == 3 and c == 0:
            cell_color = C_START
            txt, txt_color = 'S', 'white'
        elif r == 3 and c == 11:
            cell_color = C_GOAL
            txt, txt_color = 'G', 'white'
        elif r == 3 and 1 <= c <= 10:
            cell_color = C_CLIFF
            txt, txt_color = '×', 'white'
        rect = patches.Rectangle((cx, cy), cw, ch, facecolor=cell_color,
                                 edgecolor='#94A3B8', linewidth=0.75, zorder=3)
        ax.add_patch(rect)
        if txt:
            ax.text(cx + cw / 2, cy + ch / 2, txt, color=txt_color,
                    fontsize=8, fontweight='bold', ha='center', va='center', zorder=4)

# Sarsa 安全路径 (虚线) 与 Q-learning 最短路径 (实线)
sarsa_x = [gx + 0.5 * cw, gx + 0.5 * cw, gx + 11.5 * cw, gx + 11.5 * cw]
sarsa_y = [gy + 0.5 * ch, gy + 3.5 * ch, gy + 3.5 * ch, gy + 0.5 * ch]
ax.plot(sarsa_x, sarsa_y, color=C_TEAL, lw=1.8, ls='--', zorder=5)
ax.annotate('', xy=(gx + 11.5 * cw, gy + 0.85 * ch), xytext=(gx + 11.5 * cw, gy + 1.45 * ch),
            arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.8), zorder=5)

ql_x = [gx + 0.5 * cw, gx + 0.5 * cw, gx + 11.5 * cw, gx + 11.5 * cw]
ql_y = [gy + 0.5 * ch, gy + 1.5 * ch, gy + 1.5 * ch, gy + 0.5 * ch]
ax.plot(ql_x, ql_y, color=C_AMBER, lw=1.8, ls='-', zorder=5)
ax.annotate('', xy=(gx + 8.5 * cw, gy + 1.5 * ch), xytext=(gx + 7.5 * cw, gy + 1.5 * ch),
            arrowprops=dict(arrowstyle='->', color=C_AMBER, lw=1.8), zorder=5)

# 网格图例说明（拆分为两行，避免拥挤）
ax.text(0.65, 5.50, "S: 起点   G: 终点   ×: 悬崖 (-100)",
        fontsize=7.8, color=C_MUTED, ha='left', va='center', zorder=4)
ax.text(0.65, 5.29, "--- Sarsa 安全路径   — Q-learning 最短路径",
        fontsize=7.8, color=C_MUTED, ha='left', va='center', zorder=4)

# 环境要素子卡片（均分行排布，留足边距）
sub_specs = [
    (3.96, 1.06, "状态空间 (State Space)",
     "• 离散网格索引：$s = \\mathrm{row}\\times 12 + \\mathrm{col}$\n• 状态范围：$s \\in \\{0..47\\}$（共 48 格）"),
    (2.34, 1.38, "动作空间 (Action Space)",
     "• 4 个离散动作：$a \\in \\{0, 1, 2, 3\\}$\n• 0: $\\uparrow$ 上   1: $\\rightarrow$ 右\n• 2: $\\downarrow$ 下   3: $\\leftarrow$ 左"),
    (0.65, 1.46, "奖励函数 (Reward Function)",
     "• 常规移动：$-1$（每步代价）\n• 掉入悬崖：$-100$ 并回到起点 $S$\n• 到达终点 $G$：$0$（当前回合终止）")
]
for sy, sh, stitle, sbody in sub_specs:
    draw_card(0.62, sy, 3.91, sh, bg_color=C_BLUE_BG, border_color='#93C5FD', lw=1.0, radius=0.08)
    ax.text(0.76, sy + sh - 0.20, stitle, fontsize=8.8, fontweight='bold', color=C_BLUE, va='center', zorder=4)
    ax.text(0.76, sy + (sh - 0.30) / 2, sbody, fontsize=8.0, color=C_TEXT, va='center', linespacing=1.42, zorder=4)

# ==========================================
# 中部模块：智能体与 ε-贪婪策略
# ==========================================
draw_card(5.85, 0.45, 4.15, 5.45,
          title="智能体与 ε-贪婪策略模块",
          header_color=C_TEAL, border_color=C_TEAL, lw=1.6, header_h=0.44, title_size=10.5)

# 子卡片 1：ε-贪婪探索策略
draw_card(6.05, 4.12, 3.75, 1.18, bg_color=C_TEAL_BG, border_color='#5EEAD4', lw=1.0, radius=0.08)
ax.text(6.18, 5.10, "ε-贪婪策略 (ε-Greedy Policy)", fontsize=8.8, fontweight='bold', color=C_TEAL, va='center', zorder=4)
ax.text(6.18, 4.56, "• 概率 $\\varepsilon$：随机探索动作 $a_t$\n• 概率 $1-\\varepsilon$：贪婪利用\n  $a_t = \\arg\\max_a Q(s_t, a)$",
        fontsize=7.9, color=C_TEXT, va='center', linespacing=1.35, zorder=4)

# 子卡片 2：Q 值表 Q(s, a)
draw_card(6.05, 2.26, 3.75, 1.62, bg_color='#FFFFFF', border_color='#5EEAD4', lw=1.0, radius=0.08)
ax.text(6.18, 3.68, "Q 值表 (Q-Table: 48 × 4)", fontsize=8.8, fontweight='bold', color=C_TEAL, va='center', zorder=4)

tx, ty = 6.22, 2.58
col_w = 0.68
row_h = 0.27
t_headers = ['s \\ a', '0 (↑)', '1 (→)', '2 (↓)', '3 (←)']
t_rows = [['s₀', '...', '...', '...', '...'], ['s_t', 'q₀', 'q₁*', 'q₂', 'q₃']]
for r_idx, row_vals in enumerate([t_headers] + t_rows):
    for c_idx, val in enumerate(row_vals):
        rx = tx + c_idx * col_w
        ry = ty + (2 - r_idx) * row_h
        fc = C_TEAL_BG if (r_idx == 0 or c_idx == 0) else ('#FEF3C7' if (r_idx == 2 and c_idx == 2) else 'white')
        ax.add_patch(patches.Rectangle((rx, ry), col_w, row_h, facecolor=fc, edgecolor='#94A3B8', lw=0.7, zorder=4))
        ax.text(rx + col_w / 2, ry + row_h / 2, val, fontsize=7.6, ha='center', va='center',
                fontweight='bold' if r_idx == 0 else 'normal', color=C_TEXT, zorder=5)

ax.text(6.18, 2.39, "• 输入状态 $s_t$ 查表输出动作 $a_t$", fontsize=7.8, color=C_MUTED, va='center', zorder=4)

# 子卡片 3：状态转移采样
draw_card(6.05, 0.65, 3.75, 1.35, bg_color=C_TEAL_BG, border_color='#5EEAD4', lw=1.0, radius=0.08)
ax.text(6.18, 1.80, "交互与转移样本 (Transition)", fontsize=8.8, fontweight='bold', color=C_TEAL, va='center', zorder=4)
ax.text(6.18, 1.20, "• 收集经验元组 $(s_t, a_t, r_t, s_{t+1})$\n• 同策略 Sarsa 需额外采样下一动作 $a_{t+1}$\n• 样本送入 TD 更新模块计算误差",
        fontsize=7.9, color=C_TEXT, va='center', linespacing=1.38, zorder=4)

# 智能体内部连接箭头
draw_arrow((7.92, 3.88), (7.92, 4.12), lw=1.3, color=C_TEAL)
draw_arrow((7.92, 2.00), (7.92, 2.26), lw=1.3, color=C_TEAL)

# ==========================================
# 中上方模块：实验评估与对比
# ==========================================
draw_card(5.85, 6.18, 4.15, 1.92,
          title="实验评估与对比",
          header_color=C_SLATE, border_color=C_SLATE, lw=1.4, header_h=0.40, title_size=9.8)
ax.text(6.03, 7.05, "• 每回合累计回报 (Episode Return) 收敛曲线\n• 悬崖跌落次数 (Cliff Falls) 统计对比\n• 策略路径对比：Sarsa 安全绕行\n  vs Q-learning 贴近悬崖最短路径",
        fontsize=8.0, color=C_TEXT, va='center', linespacing=1.38, zorder=4)

# ==========================================
# 右侧模块：时序差分更新模块 (TD Update)
# ==========================================
draw_card(11.05, 0.45, 4.55, 7.65,
          title="时序差分更新模块 (TD Update)",
          header_color=C_AMBER, border_color=C_AMBER, lw=1.6, header_h=0.44, title_size=10.5)

# Sarsa 卡片
draw_card(11.25, 4.30, 4.15, 3.12, bg_color=C_AMBER_BG, border_color='#FCD34D', lw=1.2, radius=0.09)
ax.text(11.42, 7.20, "Sarsa（同策略 On-Policy）", fontsize=9.5, fontweight='bold', color='#B45309', va='center', zorder=4)
# 公式框（分成两行，避免公式过长溢出卡片）
draw_card(11.40, 5.95, 3.85, 0.96, bg_color='#FFFFFF', border_color='#F59E0B', lw=1.0, radius=0.06)
ax.text(13.32, 6.62, "$Q(s_t, a_t) \\leftarrow Q(s_t, a_t) + \\alpha\\,\\delta_t$",
        fontsize=8.6, fontweight='bold', color=C_TEXT, ha='center', va='center', zorder=5)
ax.text(13.32, 6.20, "$\\delta_t = r_t + \\gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)$",
        fontsize=8.2, color=C_TEXT, ha='center', va='center', zorder=5)

ax.text(11.42, 5.08, "• 使用实际执行的下一动作 $a_{t+1}$ 更新\n• 行为策略与目标策略为同一 $\\varepsilon$-贪婪策略\n• 充分评估探索跌崖风险，偏向【安全路径】",
        fontsize=7.9, color=C_TEXT, va='center', linespacing=1.42, zorder=4)

# Q-learning 卡片
draw_card(11.25, 1.00, 4.15, 3.05, bg_color=C_AMBER_BG, border_color='#FCD34D', lw=1.2, radius=0.09)
ax.text(11.42, 3.83, "Q-learning（异策略 Off-Policy）", fontsize=9.5, fontweight='bold', color='#B45309', va='center', zorder=4)
# 公式框（分成两行，避免公式过长溢出卡片）
draw_card(11.40, 2.58, 3.85, 0.96, bg_color='#FFFFFF', border_color='#F59E0B', lw=1.0, radius=0.06)
ax.text(13.32, 3.25, "$Q(s_t, a_t) \\leftarrow Q(s_t, a_t) + \\alpha\\,\\delta_t$",
        fontsize=8.6, fontweight='bold', color=C_TEXT, ha='center', va='center', zorder=5)
ax.text(13.32, 2.83, "$\\delta_t = r_t + \\gamma \\max_a Q(s_{t+1}, a) - Q(s_t, a_t)$",
        fontsize=8.2, color=C_TEXT, ha='center', va='center', zorder=5)

ax.text(11.42, 1.72, "• 使用下一状态贪婪最大值 $\\max_a Q(s_{t+1}, a)$\n• 行为策略与目标最优策略分离\n• 倾向贴近悬崖边缘的【最短路径】",
        fontsize=7.9, color=C_TEXT, va='center', linespacing=1.42, zorder=4)

# 底部超参数说明
ax.text(13.32, 0.70, "核心超参数：学习率 $\\alpha$  |  折扣因子 $\\gamma$  |  探索率 $\\varepsilon$",
        fontsize=8.2, fontweight='bold', color='#92400E', ha='center', va='center', zorder=4)

# ==========================================
# 模块间主控制流箭头（拉宽模块间距，标签多行化减少重叠）
# ==========================================
# 环境 -> 智能体
draw_arrow((4.75, 4.75), (5.85, 4.75), label="状态 $s_t$\n奖励 $r_t$", offset=(0, 0.42), fontsize=7.8)

# 智能体 -> 环境
draw_arrow((5.85, 2.75), (4.75, 2.75), label="动作 $a_t$", offset=(0, -0.28), fontsize=7.8)

# 智能体 -> TD更新
draw_arrow((10.00, 4.75), (11.05, 4.75), label="转移样本\n$(s_t,a_t,r_t,s_{t+1})$", offset=(0, 0.46), fontsize=7.5)

# TD更新 -> 智能体
draw_arrow((11.05, 2.55), (10.00, 2.55), label="更新\n$Q(s, a)$", offset=(0, -0.34), fontsize=7.6)

# TD更新 -> 实验评估
draw_arrow((11.05, 7.10), (10.00, 7.10), label="训练\n指标", offset=(0, 0.34), fontsize=7.5)

plt.tight_layout(pad=0.25)
plt.savefig("cliffwalking_sarsa_qlearning_arch.png", dpi=300, bbox_inches='tight', facecolor=C_BG)
plt.savefig("cliffwalking_sarsa_qlearning_arch.svg", bbox_inches='tight', facecolor=C_BG)
print("已成功生成精简紧凑版 PNG 与 SVG 图表！")
plt.show()
