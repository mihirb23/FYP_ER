import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(1, 1, figsize=(15, 9))
ax.set_xlim(0, 15)
ax.set_ylim(0, 9)
ax.axis('off')

# colour palette
colors = {
    'input': '#E8F5E9',
    'feature': '#BBDEFB',
    'threshold': '#B3E5FC',
    'weight': '#FFE0B2',
    'aggregate': '#FFCC80',
    'logistic': '#CE93D8',
    'prob': '#F48FB1',
    'decision': '#A5D6A7',
    'detail': '#F5F5F5',
    'exact': '#C8E6C9',
    'jaccard': '#B2DFDB',
    'tfidf': '#B2EBF2',
}
border = '#37474F'

def draw_box(ax, x, y, w, h, label, sublabel='', color='#fff', fontsize=10, sublabel_size=7):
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

def draw_arrow(ax, x1, y1, x2, y2, color='#546E7A'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))

# title
ax.text(7.5, 8.6, 'Fellegi-Sunter Probabilistic Pipeline for Entity Resolution',
        ha='center', va='center', fontsize=14, fontweight='bold', color='#1A237E')
ax.text(7.5, 8.25, '15 Features | 5 Attributes × 3 Similarity Types | Neutral Prior (λ = 0.5)',
        ha='center', va='center', fontsize=9, color='#546E7A')

# stage 1: input records
draw_box(ax, 0.3, 6.9, 2.5, 1.0, 'Record Pair', 'Record A & Record B', colors['input'], fontsize=11)

# list out the 5 attributes
attr_y = 6.0
attr_labels = ['Company\nName', 'Security\nName', 'Symbol', 'Market\nCategory', 'Financial\nStatus']
attr_x_start = 0.3
attr_w = 2.5
for i, attr in enumerate(attr_labels):
    ax.text(attr_x_start + attr_w/2, attr_y - i*0.38, f'• {attr.replace(chr(10), " ")}',
            ha='center', va='center', fontsize=7, color='#37474F')

draw_arrow(ax, 2.8, 7.4, 3.5, 7.4)

# stage 2: feature extraction box
fe_x = 3.5
fe_y = 5.5
fe_w = 3.5
fe_h = 2.6

rect = patches.FancyBboxPatch((fe_x, fe_y), fe_w, fe_h, boxstyle="round,pad=0.15",
                               facecolor=colors['feature'], edgecolor=border, linewidth=2)
ax.add_patch(rect)
ax.text(fe_x + fe_w/2, fe_y + fe_h - 0.25, 'Feature Extraction', ha='center', va='center',
        fontsize=11, fontweight='bold', color='#1A237E')
ax.text(fe_x + fe_w/2, fe_y + fe_h - 0.55, '3 types × 5 attributes = 15 features',
        ha='center', va='center', fontsize=7.5, color='#37474F')

# three similarity type sub-boxes
sub_w = 2.9
sub_h = 0.5
sub_x = fe_x + 0.3

draw_box(ax, sub_x, fe_y + 1.3, sub_w, sub_h, 'Exact Match', '5 binary features',
         colors['exact'], fontsize=8, sublabel_size=6.5)

draw_box(ax, sub_x, fe_y + 0.7, sub_w, sub_h, 'Jaccard Similarity', '5 token-set features',
         colors['jaccard'], fontsize=8, sublabel_size=6.5)

draw_box(ax, sub_x, fe_y + 0.1, sub_w, sub_h, 'TF-IDF Cosine', '5 cosine similarity features',
         colors['tfidf'], fontsize=8, sublabel_size=6.5)

draw_arrow(ax, fe_x + fe_w, 6.8, 8.0, 6.8)

# stage 3: threshold discretisation
draw_box(ax, 8.0, 6.3, 2.8, 1.0, 'Threshold\nDiscretisation',
         'agree (1) / disagree (0)', colors['threshold'], fontsize=10, sublabel_size=7)

# little note about how thresholds work
thresh_text = (
    "Thresholds:\n"
    "ROC-optimized\n"
    "or bounded [0.25, 0.90]\n"
    "or fallback defaults"
)
props = dict(boxstyle='round,pad=0.3', facecolor='#FAFAFA', edgecolor='#BDBDBD', alpha=0.9)
ax.text(9.4, 5.7, thresh_text, ha='center', va='center', fontsize=6.5,
        color='#37474F', bbox=props, linespacing=1.4)

draw_arrow(ax, 10.8, 6.8, 11.5, 6.8)

# stage 4: weight calculation
draw_box(ax, 11.5, 6.2, 3.0, 1.2, 'Weight Calculation', '', colors['weight'], fontsize=10)

# the m/u formulas
ax.text(13.0, 6.95, 'If agree:', ha='center', va='center', fontsize=7, color='#37474F', fontweight='bold')
ax.text(13.0, 6.7, 'w = log₂(m / u)', ha='center', va='center', fontsize=8, color='#E65100',
        fontweight='bold')
ax.text(13.0, 6.45, 'If disagree:', ha='center', va='center', fontsize=7, color='#37474F', fontweight='bold')
ax.text(13.0, 6.2, 'w = log₂((1−m) / (1−u))', ha='center', va='center', fontsize=7.5,
        color='#E65100', fontweight='bold')

draw_arrow(ax, 13.0, 6.1, 13.0, 5.3)

# stage 5: sum up all the weights
draw_box(ax, 11.0, 4.2, 3.5, 1.0, 'Sum of Weights + Prior',
         'Match Weight = prior_w + Σwᵢ', colors['aggregate'], fontsize=10, sublabel_size=7.5)

# prior is neutral (0.5 => weight of 0)
ax.text(10.4, 4.7, 'Prior\nweight\n= 0.0\n(λ=0.5)', ha='center', va='center',
        fontsize=6.5, color='#E65100', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFF3E0', edgecolor='#FFB74D', alpha=0.9))

draw_arrow(ax, 12.75, 4.1, 12.75, 3.5)

# stage 6: convert to probability with logistic
draw_box(ax, 10.5, 2.4, 4.0, 1.0, 'Logistic Transformation', '', colors['logistic'], fontsize=10)
ax.text(12.5, 2.7, 'odds = 2^(match_weight)', ha='center', va='center',
        fontsize=8, color='#4A148C', fontweight='bold')
ax.text(12.5, 2.45, 'P(match) = odds / (1 + odds)', ha='center', va='center',
        fontsize=8, color='#4A148C', fontweight='bold')

draw_arrow(ax, 12.5, 2.3, 12.5, 1.7)

# stage 7: final decision
draw_box(ax, 10.5, 0.6, 4.0, 1.0, 'Decision', '', colors['decision'], fontsize=10)

# different thresholds depending on whether company names matched
ax.text(12.5, 1.15, 'Same company: threshold = 0.42', ha='center', va='center',
        fontsize=7.5, color='#1B5E20', fontweight='bold')
ax.text(12.5, 0.85, 'Diff company: threshold = 0.90', ha='center', va='center',
        fontsize=7.5, color='#1B5E20', fontweight='bold')
ax.text(12.5, 0.55, 'Default: threshold = 0.70', ha='center', va='center',
        fontsize=7.5, color='#37474F')

# feature quality legend table
legend_x = 0.3
legend_y = 0.3
legend_w = 6.5
legend_h = 4.5

rect = patches.FancyBboxPatch((legend_x, legend_y), legend_w, legend_h,
                               boxstyle="round,pad=0.15", facecolor='#FAFAFA',
                               edgecolor='#BDBDBD', linewidth=1)
ax.add_patch(rect)
ax.text(legend_x + legend_w/2, legend_y + legend_h - 0.25, 'Learned Parameters (Feature Quality)',
        ha='center', va='center', fontsize=9, fontweight='bold', color='#1A237E')

# table header
table_y = legend_y + legend_h - 0.65
headers = ['Feature', 'm', 'u', 'Weight', 'Useful?']
col_x = [0.6, 2.8, 3.7, 4.7, 5.8]
for i, h in enumerate(headers):
    ax.text(col_x[i], table_y, h, ha='left', va='center', fontsize=7,
            fontweight='bold', color='#37474F')

ax.plot([0.5, 6.6], [table_y - 0.12, table_y - 0.12], color='#BDBDBD', lw=0.8)

# the actual feature data for the table
features = [
    ('company_exact', '0.99', '0.01', '6.63', 'Yes', True),
    ('company_jaccard', '0.95', '0.05', '4.25', 'Yes', True),
    ('company_tfidf', '0.95', '0.05', '4.25', 'Yes', True),
    ('security_tfidf', '0.79', '0.33', '1.25', 'Yes', True),
    ('security_jaccard', '0.76', '0.35', '1.14', 'Yes', True),
    ('market_cat_exact', '0.92', '0.48', '0.95', 'Yes', True),
    ('symbol_exact', '0.05', '0.05', '0.00', 'No', False),
    ('financial_status', '0.95', '0.88', '0.11', 'No', False),
]

for i, (feat, m, u, w, useful, is_useful) in enumerate(features):
    row_y = table_y - 0.35 - i * 0.32
    fc = '#2E7D32' if is_useful else '#B71C1C'
    ax.text(col_x[0], row_y, feat, ha='left', va='center', fontsize=6.5, color='#37474F')
    ax.text(col_x[1], row_y, m, ha='left', va='center', fontsize=6.5, color='#37474F')
    ax.text(col_x[2], row_y, u, ha='left', va='center', fontsize=6.5, color='#37474F')
    ax.text(col_x[3], row_y, w, ha='left', va='center', fontsize=6.5, color='#37474F')
    ax.text(col_x[4], row_y, useful, ha='left', va='center', fontsize=6.5, color=fc, fontweight='bold')

# basically company_exact carries most of the weight
insight_text = "Key: company_exact dominates\nwith weight 6.63 (m/u ratio = 99)"
ax.text(3.55, 0.55, insight_text, ha='center', va='center', fontsize=6.5,
        color='#E65100', style='italic', linespacing=1.4)

# arrow from input down to the attributes list
draw_arrow(ax, 1.55, 6.9, 1.55, 6.05)
ax.text(1.55, 6.5, '5 attributes', ha='center', va='center', fontsize=7, color='#546E7A', rotation=90)

plt.tight_layout()
plt.savefig('/Users/mihirbhupathiraju/ER/diagrams/fellegi_sunter_pipeline.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('/Users/mihirbhupathiraju/ER/diagrams/fellegi_sunter_pipeline.pdf', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Fellegi-Sunter pipeline diagram saved!")
