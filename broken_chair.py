import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageFilter, UnidentifiedImageError
import numpy as np

def create_cnn_visualization_fixed(image_path):
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Load and process the chair image
    try:
        with Image.open(image_path) as im:
            original_image = im.convert("RGB").resize((120, 120))
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        original_image = Image.new('RGB', (120, 120), color='brown')
        pixels = np.array(original_image)
        pixels[30:90, 40:80] = [101, 67, 33]  # Chair back
        pixels[70:110, 20:100] = [139, 90, 43]  # Chair seat
        original_image = Image.fromarray(pixels.astype('uint8'))

    # Create processed versions for each layer
    edge_image = original_image.filter(ImageFilter.FIND_EDGES)
    texture_image = original_image.filter(ImageFilter.BLUR)
    shape_image = original_image.filter(ImageFilter.SHARPEN)
    pattern_image = original_image.filter(ImageFilter.EMBOSS)
    object_image = original_image.filter(ImageFilter.EDGE_ENHANCE)
    pooled_image = original_image.resize((60, 60))

    positions = {
        'input': (0.5, 4),
        'conv1': (2.5, 4),
        'conv2': (4.5, 4),
        'pool': (6.5, 3.9),
        'fc': (8.5, 3.9),
        'output': (10.5, 3.9)
    }

    # Input
    ax.imshow(original_image, extent=(positions['input'][0], positions['input'][0]+1.2, 
                                     positions['input'][1], positions['input'][1]+1.2))
    ax.text(positions['input'][0] + 0.6, positions['input'][1] - 0.15, 
           'Input Image\n(Lawn Chair)', ha='center', va='top', fontsize=10, fontweight='bold',
           color='darkblue')

    # Conv1
    conv1_images = [edge_image, texture_image, shape_image]
    conv1_labels = ['Edges', 'Textures', 'Shapes']
    for i, (img, label) in enumerate(zip(conv1_images, conv1_labels)):
        y_pos = positions['conv1'][1] + (i - 1) * 1.3
        img_resized = img.resize((80, 80))
        ax.imshow(img_resized, extent=(positions['conv1'][0], positions['conv1'][0]+0.8, 
                                      y_pos, y_pos+0.8))
        ax.text(positions['conv1'][0] + 0.4, y_pos - 0.1, 
               label, ha='center', va='top', fontsize=9, fontweight='bold')
    ax.text(positions['conv1'][0] + 0.4, positions['conv1'][1] - 2.0,
           'Convolutional Layer 1\n(Feature Detection)', ha='center', va='bottom',
           fontsize=10, fontweight='bold', color='darkblue')

    # Conv2
    conv2_images = [pattern_image, object_image]
    conv2_labels = ['Patterns', 'Objects']
    for i, (img, label) in enumerate(zip(conv2_images, conv2_labels)):
        y_pos = positions['conv2'][1] + (i - 0.5) * 1.1
        img_resized = img.resize((80, 80))
        ax.imshow(img_resized, extent=(positions['conv2'][0], positions['conv2'][0]+0.8, 
                                      y_pos, y_pos+0.8))
        ax.text(positions['conv2'][0] + 0.4, y_pos - 0.1, 
               label, ha='center', va='top', fontsize=9, fontweight='bold')
    ax.text(positions['conv2'][0] + 0.4, positions['conv2'][1] - 1.2, 
           'Convolutional Layer 2\n(Complex Features)', ha='center', va='bottom', 
           fontsize=10, fontweight='bold', color='darkblue')
    
    # Pooling
    ax.imshow(pooled_image, extent=(
        positions['pool'][0], positions['pool'][0]+0.6, 
        positions['pool'][1] + 0.3, positions['pool'][1] + 0.9
    ))
    ax.text(positions['pool'][0] + 0.3, positions['pool'][1] - 0.15, 
           'Pooling Layer\n(Size Reduction)', ha='center', va='bottom', 
           fontsize=10, fontweight='bold', color='darkblue')
    
    # Fully Connected
    for i in range(3):
        y_pos = positions['fc'][1] + (i - 1) * 0.4 + 0.6
        circle = patches.Circle((positions['fc'][0] + 0.3, y_pos), 0.15, 
                              linewidth=2, edgecolor='purple', facecolor='lavender')
        ax.add_patch(circle)
    ax.text(positions['fc'][0] + 0.3, positions['fc'][1] - 0.36, 
           'Fully Connected\n(Abstract Features)', ha='center', va='bottom', 
           fontsize=10, fontweight='bold', color='darkblue')
    
    # Output
    output_radius = 0.4
    output_center = (positions['output'][0] + 0.3, positions['output'][1] + 0.6)
    circle = patches.Circle(output_center, output_radius, 
                          linewidth=3, edgecolor='red', facecolor='pink')
    ax.add_patch(circle)
    ax.text(output_center[0], output_center[1], 
           'Broken', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(positions['output'][0] + 0.3, positions['output'][1] - 0.25, 
           'Classification\nOutput', ha='center', va='bottom', fontsize=10, fontweight='bold', 
           color='darkblue')
    
    # Arrows with consistent alignment
    arrow_props = dict(arrowstyle='->', lw=3.5, color='firebrick', linestyle='dashed')
    # Input → Conv1 (fix alignment to match others)
    ax.annotate('', xy=(positions['conv1'][0] - 0.05, positions['conv1'][1] + 0.5), 
                xytext=(positions['input'][0] + 1.25, positions['input'][1] + 0.5), 
                arrowprops=arrow_props)
    # Conv1 → Conv2
    ax.annotate('', xy=(positions['conv2'][0] - 0.05, positions['conv2'][1] + 0.5), 
                xytext=(positions['conv1'][0] + 0.85, positions['conv1'][1] + 0.5), 
                arrowprops=arrow_props)
    # Conv2 → Pool
    ax.annotate('', xy=(positions['pool'][0] - 0.05, positions['pool'][1] + 0.6), 
                xytext=(positions['conv2'][0] + 0.85, positions['conv2'][1] + 0.5), 
                arrowprops=arrow_props)
    # Pool → FC
    ax.annotate('', xy=(positions['fc'][0] + 0.15, positions['fc'][1] + 0.6), 
                xytext=(positions['pool'][0] + 0.65, positions['pool'][1] + 0.6), 
                arrowprops=arrow_props)
    # FC → Output
    ax.annotate('', 
                xy=(output_center[0] - output_radius, output_center[1]), 
                xytext=(positions['fc'][0] + 0.50, positions['fc'][1] + 0.6), 
                arrowprops=arrow_props)
    
    ax.set_xlim(-0.2, 13.0)
    ax.set_ylim(2.5, 6.5)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout()
    return fig

# Run fixed visualization
image_path = './broken_chair.jpg' 
fig_fixed = create_cnn_visualization_fixed(image_path)
plt.show()

# Run the visualization
def main():
    fig = create_cnn_visualization_fixed(image_path)
    plt.show()
    fig.savefig('./broken_chair_cnn_architecture.png', dpi=300, bbox_inches='tight')
    print("CNN architecture diagram saved as 'broken_chair_cnn_architecture.png'")
