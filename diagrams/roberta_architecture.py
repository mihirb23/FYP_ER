import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe

fig, ax = plt.subplots(1, 1, figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')

# colours for each part of the diagram
colors = {
    'input': '#E8F5E9',
    'tokeniser': '#C8E6C9',
    'embedding': '#BBDEFB',
    'transformer': '#90CAF9',
    'cls': '#CE93D8',
    'dense': '#FFCC80',
    'output': '#EF9A9A',
    'softmax': '#F48FB1',
    'decision': '#A5D6A7',
}
border = '#37474F'

def draw_box(ax, x, y, w, h, label, sublabel, color, fontsize=10, sublabel_size=7.5):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                   facecolor=color, edgecolor=border, linewidth=1.5)
    ax.add_patch(rect)
    if sublabel:
        ax.text(x + w/2, y + h/2 + 0.15, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#212121')
        ax.text(x + w/2, y + h/2 - 0.2, sublabel, ha='center', va='center',
                fontsize=sublabel_size, color='#424242', style='italic')
    else:
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#212121')

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#546E7A', lw=1.8))

# title
ax.text(7, 7.6, 'RoBERTa Model Architecture for Entity Resolution',
        ha='center', va='center', fontsize=14, fontweight='bold', color='#1A237E')
ax.text(7, 7.2, '124,647,170 Parameters | Fine-tuned roberta-base',
        ha='center', va='center', fontsize=9, color='#546E7A')

# row 1: input layer
y_row1 = 5.8
draw_box(ax, 0.3, y_row1, 3.0, 0.9, 'Input Text', 'Record 1 ⊕ Record 2', colors['input'])
# show what the input string looks like
ax.text(1.8, 5.5, '"Company: X | Security: Y | Symbol: Z | Market: M | Status: S"',
        ha='center', va='center', fontsize=6.5, color='#616161', style='italic')

draw_arrow(ax, 3.3, y_row1 + 0.45, 4.0, y_row1 + 0.45)

draw_box(ax, 4.0, y_row1, 2.5, 0.9, 'BPE Tokeniser', 'max_length=128', colors['tokeniser'])

draw_arrow(ax, 6.5, y_row1 + 0.45, 7.2, y_row1 + 0.45)

draw_box(ax, 7.2, y_row1, 3.2, 0.9, 'Token Embeddings', '[50,265 × 768]', colors['embedding'])

draw_arrow(ax, 10.4, y_row1 + 0.45, 11.0, y_row1 + 0.45)

draw_box(ax, 11.0, y_row1, 2.5, 0.9, 'Position Embed', '[514 × 768]', colors['embedding'])

# arrow going down to the transformer
ax.annotate('', xy=(7, 4.8), xytext=(8.8, y_row1),
            arrowprops=dict(arrowstyle='->', color='#546E7A', lw=1.8))

# row 2: the big transformer block
y_row2 = 3.2
transformer_x = 2.0
transformer_w = 10.0
transformer_h = 1.5

rect = patches.FancyBboxPatch((transformer_x, y_row2), transformer_w, transformer_h,
                               boxstyle="round,pad=0.15", facecolor=colors['transformer'],
                               edgecolor=border, linewidth=2)
ax.add_patch(rect)
ax.text(7, y_row2 + 1.25, '12 Transformer Encoder Layers', ha='center', va='center',
        fontsize=12, fontweight='bold', color='#1A237E')
ax.text(7, y_row2 + 0.85, '× 12 identical layers', ha='center', va='center',
        fontsize=8, color='#37474F')

# stuff inside each transformer layer
sub_y = y_row2 + 0.15
sub_h = 0.55

# attention
draw_box(ax, 2.3, sub_y, 2.8, sub_h, 'Multi-Head Attention',
         'Q,K,V: [768×768]', '#E3F2FD', fontsize=8, sublabel_size=6.5)

draw_arrow(ax, 5.1, sub_y + sub_h/2, 5.5, sub_y + sub_h/2)

# add & norm
draw_box(ax, 5.5, sub_y, 1.5, sub_h, 'Add & Norm', '', '#E8EAF6', fontsize=8)

draw_arrow(ax, 7.0, sub_y + sub_h/2, 7.4, sub_y + sub_h/2)

# feed-forward network
draw_box(ax, 7.4, sub_y, 2.6, sub_h, 'Feed-Forward', '[768→3072→768]',
         '#E3F2FD', fontsize=8, sublabel_size=6.5)

draw_arrow(ax, 10.0, sub_y + sub_h/2, 10.4, sub_y + sub_h/2)

# another add & norm
draw_box(ax, 10.4, sub_y, 1.3, sub_h, 'Add & Norm', '', '#E8EAF6', fontsize=8)

# down to classification head
draw_arrow(ax, 7, y_row2, 7, 2.7)

# row 3: classification head (CLS -> dense -> softmax)
y_row3 = 1.7

draw_box(ax, 1.0, y_row3, 2.2, 0.85, '[CLS] Token', '768-dim vector', colors['cls'])

draw_arrow(ax, 3.2, y_row3 + 0.425, 3.8, y_row3 + 0.425)

draw_box(ax, 3.8, y_row3, 2.4, 0.85, 'Dense Layer', '[768 × 768]', colors['dense'])

draw_arrow(ax, 6.2, y_row3 + 0.425, 6.8, y_row3 + 0.425)

draw_box(ax, 6.8, y_row3, 1.5, 0.85, 'Tanh', 'activation', colors['dense'])

draw_arrow(ax, 8.3, y_row3 + 0.425, 8.9, y_row3 + 0.425)

draw_box(ax, 8.9, y_row3, 2.0, 0.85, 'Output Proj', '[768 → 2]', colors['output'])

draw_arrow(ax, 10.9, y_row3 + 0.425, 11.5, y_row3 + 0.425)

draw_box(ax, 11.5, y_row3, 1.8, 0.85, 'Softmax', 'P(match)', colors['softmax'])

# down to final decision
draw_arrow(ax, 12.4, y_row3, 12.4, 1.15)

# match or no match
draw_box(ax, 10.8, 0.3, 3.0, 0.75, 'Match / No Match', 'threshold: 0.9999', colors['decision'])

# side labels for the three sections
ax.text(0.15, 7.0, 'Input\nLayer', ha='center', va='center', fontsize=7,
        color='#2E7D32', fontweight='bold', rotation=90)
ax.text(0.8, 3.95, 'Encoder\nBlock', ha='center', va='center', fontsize=7,
        color='#1565C0', fontweight='bold', rotation=90)
ax.text(0.15, 2.1, 'Classification\nHead', ha='center', va='center', fontsize=7,
        color='#6A1B9A', fontweight='bold', rotation=90)

# param count breakdown
param_text = (
    "Parameter Breakdown:\n"
    "Embeddings: 38.6M\n"
    "12 Encoder Layers: 85.1M\n"
    "Classification Head: 0.6M\n"
    "Total: 124.6M"
)
props = dict(boxstyle='round,pad=0.4', facecolor='#FAFAFA', edgecolor='#BDBDBD', alpha=0.9)
ax.text(1.8, 0.65, param_text, ha='center', va='center', fontsize=7,
        color='#37474F', bbox=props, linespacing=1.5)

plt.tight_layout()
plt.savefig('/Users/mihirbhupathiraju/ER/diagrams/roberta_architecture.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('/Users/mihirbhupathiraju/ER/diagrams/roberta_architecture.pdf', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("RoBERTa architecture diagram saved!")
