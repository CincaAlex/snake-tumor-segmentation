import os
import sys

from io_utils import load_gray, load_color, find_marked_pair
from preprocessing import preprocess, edge_map, detect_modality
from init_contour import auto_init, manual_init
from viz import show_three
from snakes import kass_classic, balloon, bfgs_snake


ALGORITHMS = [
    ('Kass clasic (1988)', kass_classic),
    ('Balloon snake (Cohen 1991)', balloon),
    ('BFGS snake (minimizare numerica)', bfgs_snake),
]


def choose_algorithm():
    print('\n=== Segmentare tumori prin contur activ ===\n')
    print('Algoritmi disponibili:')
    for i, (name, _) in enumerate(ALGORITHMS, start=1):
        print(f'  {i}. {name}')
    print('  0. Iesire')
    while True:
        try:
            choice = input(f'\nAlege algoritmul [0-{len(ALGORITHMS)}]: ').strip()
            idx = int(choice)
            if idx == 0:
                return None
            if 1 <= idx <= len(ALGORITHMS):
                return idx - 1
            print('Numar invalid.')
        except ValueError:
            print('Trebuie sa fie un numar.')
        except (KeyboardInterrupt, EOFError):
            print('\nIesire.')
            sys.exit(0)


def choose_init_mode():
    print('\nMod initializare contur:')
    print('  1. Automata (detectie ROI)')
    print('  2. Semi-automata (2 click-uri: centru + raza)')
    while True:
        try:
            choice = input('Alege [1-2]: ').strip()
            idx = int(choice)
            if idx in (1, 2):
                return idx
            print('Numar invalid.')
        except ValueError:
            print('Trebuie sa fie un numar.')
        except (KeyboardInterrupt, EOFError):
            sys.exit(0)


def choose_image():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    initial_dir = os.path.join(project_dir, 'Imagini')
    if not os.path.isdir(initial_dir):
        initial_dir = project_dir

    # Incearca sa deschida un dialog grafic; daca tkinter lipseste, cere calea manual.
    try:
        import tkinter as tk
        from tkinter import filedialog
        print('\nSe deschide dialogul de selectare imagine...')
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update()
        path = filedialog.askopenfilename(
            parent=root,
            title='Alege o imagine pentru segmentare',
            initialdir=initial_dir,
            filetypes=[('Imagini', '*.jpg *.jpeg *.png *.bmp *.tif *.tiff'), ('Toate', '*.*')]
        )
        root.destroy()
        return path
    except ImportError:
        print('\ntkinter nu este disponibil. Introdu calea imaginii manual.')
        path = input(f'Cale imagine (Enter pentru anulare): ').strip()
        return path if path else None


def run_once():
    algo_idx = choose_algorithm()
    if algo_idx is None:
        return False
    algo_name, algo_module = ALGORITHMS[algo_idx]

    init_mode = choose_init_mode()

    image_path = choose_image()
    if not image_path:
        print('Nicio imagine selectata.')
        return True

    print(f'\nImagine: {image_path}')
    print(f'Algoritm: {algo_name}')

    modality = detect_modality(image_path)
    print(f'Modalitate detectata: {modality}')

    image = load_gray(image_path)
    pre = preprocess(image, modality)
    edges = edge_map(pre, modality=modality)

    if init_mode == 1:
        init, center, radius = auto_init(pre, modality)
        print(f'Contur initial (automat): centru={center}, raza={radius}')
    else:
        print('Selecteaza in fereastra grafica: centru + marginea cercului.')
        result = manual_init(image)
        if result is None:
            print('Selectie invalida sau anulata.')
            return True
        init, center, radius = result
        print(f'Contur initial (manual): centru={center}, raza={radius}')

    print('Rulez algoritmul...')
    contour, _ = algo_module.run(pre, init, edge_image=edges)
    print('Gata.')

    pair_path = find_marked_pair(image_path)
    marked_img = load_color(pair_path) if pair_path else None
    if pair_path:
        print(f'Pereche marcata gasita: {pair_path}')
    else:
        print('Nu s-a gasit pereche marcata.')

    show_three(image, marked_img, contour, init_contour=init, algo_name=algo_name)
    return True


def main():
    while True:
        keep_going = run_once()
        if not keep_going:
            print('\nLa revedere!')
            break


if __name__ == '__main__':
    main()