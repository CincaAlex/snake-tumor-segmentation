import matplotlib.pyplot as plt
import numpy as np


def show_three(original, marked, contour, init_contour=None, algo_name=''):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Imagine originala')
    axes[0].axis('off')

    if marked is not None:
        axes[1].imshow(marked)
    else:
        axes[1].imshow(original, cmap='gray')
        axes[1].text(0.5, 0.5, 'fara perechea marcata',
                     transform=axes[1].transAxes, ha='center', va='center', color='red')
    axes[1].set_title('Marcata manual (ground truth)')
    axes[1].axis('off')

    axes[2].imshow(original, cmap='gray')
    if init_contour is not None:
        x0 = np.append(init_contour[:, 0], init_contour[0, 0])
        y0 = np.append(init_contour[:, 1], init_contour[0, 1])
        axes[2].plot(x0, y0, '--', color='yellow', lw=1.2, label='contur initial')
    x = np.append(contour[:, 0], contour[0, 0])
    y = np.append(contour[:, 1], contour[0, 1])
    axes[2].plot(x, y, '-', color='red', lw=2, label='contur final')
    axes[2].legend(loc='lower right')
    axes[2].set_title(f'Segmentare automata ({algo_name})')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()
