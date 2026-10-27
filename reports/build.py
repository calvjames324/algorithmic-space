import base64
import re
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / 'reports/experiment_report.html'
    image_paths = [
        'algorithm_structure_100/structure.png',
        'algorithm_structure_100/cpca.png',
        'raw_algorithm_all_languages_100/figures/accuracy.png',
        'raw_algorithm_all_languages_100/figures/query_languages.png',
        'raw_algorithm_all_languages_100/figures/language_matrix.png',
        'task_cpca/top1.png',
        'task_cpca/type_matched_top1.png',
        'task_cpca/code_mean_controls.png',
        'algorithmic_infonce_gemma4_12b/figures/accuracy.png',
        'algorithmic_infonce_gemma4_12b/figures/margin.png',
        'algorithmic_infonce_gemma4_12b/figures/selected.png',
        'algorithmic_infonce_gemma4_12b/figures/heatmap.png',
        'algorithmic_infonce_gemma4_12b/figures/generalization.png',
        'algorithmic_global_retrieval_gemma4_12b/layers.png',
        'algorithmic_global_retrieval_gemma4_12b/selected.png',
        'algorithmic_global_retrieval_gemma4_12b/histogram_and_distance.png',
        'algorithmic_global_retrieval_gemma4_12b/task_differences.png',
        'comparison/layers.png',
        'comparison/selected.png',
        'algorithmic_global_probes_granite_ministral/layer_curves.png',
        'algorithmic_global_probes_granite_ministral/selected_vs_raw.png',
    ]
    sources = iter(image_paths)
    def embed(match):
        image = root / 'results' / next(sources)
        payload = base64.b64encode(image.read_bytes()).decode()
        return match.group(1) + 'data:image/png;base64,' + payload + match.group(2)
    text, count = re.subn(r'(<img\s+src=")[^"]*(")', embed, path.read_text())
    if count != len(image_paths):
        raise ValueError(f'Expected {len(image_paths)} figures, found {count}')
    path.write_text(text)
    print(f'{path}: refreshed {count} figures; historical experiment prose preserved')


if __name__ == '__main__':
    main()
