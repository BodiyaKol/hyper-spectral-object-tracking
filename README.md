# Гіперспектральний трекінг об'єктів

Експериментальний HSI-трекер для HOT2026. Він перетворює спектральні мозаїки камер VIS, NIR або RedNIR на куби з каналами спектра, подає їх до адаптованого ViPT і повертає bbox об'єкта від кадру до кадру. Початковий bbox задається для першого кадру.

Репозиторій містить preprocessing, HSI loader, адаптацію ViPT, навчання адаптерів, оцінювання, окремі RGB/false-color демонстрації та результати експериментів. HOT2026 data і завантажені модельні ваги не включені до Git.

## Автори та матеріали проєкту

- **Дарина Ничипорук (33%)** — X2Cube pipeline, PyTorch Dataset/DataLoader та dataset preprocesing.
- **Богдан Колодчак (34%)** — spectral projector, інтеграція ViPT, CNN Prompt-Adapter та візуалізація відео.
- **Тетяна Мороз (33%)** — аналіз результатів, метрики AUC/DP@20, експорт CSV і baseline scripts.

Розподіл внеску наведено в поданій [пропозиції проєкту](docs/proposal/proposal_Kolodchak_Nuchuporyk_Moroz.pdf). Матеріали до midterm-презентації мають зберігатися в [docs/slides/](docs/slides/); сам файл презентації наразі не включений до цього checkout.

## Поточний стан

- HSI VIS pipeline проходить від мозаїки до трекінгу та записує відео, CSV передбачень, метрики й графіки.
- Зафіксований запуск навчався п'ять епох на двох повних HSI-VIS відео: 1 428 валідних сусідніх пар кадрів за епоху, batch size 1. Імена цих sequence не записані у збереженій history.
- На окремій 201-кадровій `automobile4` навчені адаптери покращили метрики відносно непідлаштованих, але абсолютна точність лишилася низькою й трекер може дрейфувати на схожий об'єкт.
- Автоматичної крос-валідації, validation loop під час навчання, вибору best epoch, scheduler, optimizer resume та AMP поки немає.
- RGB/false-color ViPT та SAMURAI результати подані окремо: це не вимірювання якості HSI адаптера.

## Як працює HSI-трекер

```mermaid
flowchart LR
		A[HSI mosaic] --> B[X2Cube та вибір каналів]
		B --> C[Sensor-specific spectral projector]
		C --> D[3 pseudo-RGB канали та normalization]
		B --> E[CNN prompt adapter]
		D --> F[Заморожений ViPT]
		E --> F
		F --> G[Заморожена bbox head]
		G --> H[Передбачений bbox]
```

X2Cube розкладає один 2D mosaic кадр у куб H×W×C. VIS використовує 16 каналів із блоків 4×4, NIR — 25 каналів із блоків 5×5, RedNIR — 15 корисних каналів із блока 4×4 (порожній канал відкидається). Spectral projector — навчувані 1×1 згортки, окремі для сенсорів; спочатку кожен pseudo-RGB канал бере низьку, середню або високу спектральну смугу.

CNN prompt adapter формує просторові prompt-токени для ViPT transformer blocks. У поточній ViT-Base конфігурації це 12 наборів prompt-ів з embedding 768. Backbone та prediction head ViPT завантажуються з RGB-T checkpoint і заморожуються; optimizer оновлює projector та prompt adapter. Для кожного запуску використовується stem відповідного сенсора.

## Навчання

`HSIFramePairDataset` створює приклади з сусідніх кадрів `i` та `i+1`, якщо bbox обох кадрів валідні. Перший кадр стає template, наступний — search; bbox наступного кадру перетворюється у координати search crop. DataLoader перемішує пари на кожній епосі.

Зафіксована конфігурація п'яти епох: 1 428 optimizer steps/епоху, batch size 1, AdamW, learning rate `1e-4`, gradient clipping `0.1`; loss — Smooth L1 плюс `2 × (1 - GIoU)`. `mean_loss` — середнє сумарного loss за кроками епохи, не tracking metric і не validation loss.

За підрахунком поточної VIS моделі: 93 896 217 параметрів загалом, з них 93 358 161 заморожені параметри ViPT і 538 056 параметрів projector/CNN adapter (0.573%). Історія: [training_history.json](models/hsi_adapters/training_history.json); checkpoint `models/hsi_adapters/adapter_latest.pth` локальний та ігнорується Git.

![Frozen and trainable model parameter counts](photos_for_readme/hsi_parameter_breakdown.png)

### Loss та візуальна діагностика

![Mean training loss за п'ять епох](photos_for_readme/hsi_adapter_training_loss.png)

Loss знизився з 0.2186 до 0.1130 (приблизно на 48%). Це тренувальна крива на тих самих парах; вона не доводить узагальнення на нові відео.

Початкова pseudo-RGB проєкція VIS показана нижче. Це три спектральні смуги, відображені у RGB, а не звичайне RGB фото й не навчена проєкція.

![Початкове псевдокольорове подання HSI VIS](photos_for_readme/hsi_vis_pseudo_rgb.png)

Наступні prompt activation images отримані до навчання адаптера. Це діагностика випадкової ініціалізації, а не learned attention до цілі.

![Untrained CNN prompt activation maps](photos_for_readme/cnn_prompt_layers_untrained.png)

![Untrained prompt activation overlay](photos_for_readme/cnn_prompt_overlay_untrained.png)

## Перевірені результати HSI

Навчені й непідлаштовані ваги запускалися на `automobile4` (VIS, 16 каналів, 201 кадр, CPU). За записом цього експерименту `automobile4` не входила до двох тренувальних sequence. Це одне окреме тестове відео, а не повна оцінка HOT2026.

| Метрика | Без адаптера | З навченим адаптером |
|---|---:|---:|
| AUC | 0.0377 | 0.0702 |
| DP@20 | 0.0348 | 0.0697 |
| Mean IoU | 0.0335 | 0.0668 |
| Mean center error | 215.6 px | 155.6 px |

AUC, DP@20 та IoU зросли приблизно вдвічі, похибка центра знизилася приблизно на 27.8%. Абсолютні значення лишаються низькими: трекер може спершу вести ціль, перейти на схожий об'єкт і втратити її.

**Навчений адаптер — success curve:**

![HSI-ViPT success plot with trained adapter](photos_for_readme/hsi_trained_success.png)

**Навчений адаптер — precision curve:**

![HSI-ViPT precision plot with trained adapter](photos_for_readme/hsi_trained_precision.png)

**Для порівняння, без навчених адаптерів:**

| Success curve | Precision curve |
|---|---|
| ![Untrained adapter success plot](photos_for_readme/hsi_untrained_success.png) | ![Untrained adapter precision plot](photos_for_readme/hsi_untrained_precision.png) |

**Трекінг на `automobile4`:** зелена рамка — ground truth, червона — передбачення.

![HSI tracking preview](photos_for_readme/hsi_tracking_automobile4.gif)

Повні MP4/CSV/JSON виходи лежать локально в `results/full-model/automobile4_VIS/test_trained/` і `test_untrained/`; ці generated folders ігноруються Git.

### Універсальна мультисенсорна модель (VIS + NIR + RedNIR)

Тут описано лише те, що реально запускалося й вимірювалося. Графіки будуються командою `python scripts/cnn-adapter/plot_universal_results.py` з `outputs/train_universal/universal_run/training_history.json` і `val_eval/metrics.json`.

**1. EDA та виведені з нього параметри.** EDA сирих HSI-кубів (`results/eda/`) показало насичені пікселі зі значенням `65535`. Їх виключаємо, а вхід нормуємо на перцентиль `p99.5` ненасичених значень. Цілі здебільшого малі: медіанна сторона crop-у впирається в обмеження 320 px. Швидкість руху різна для кожного сенсора. З розподілу зсуву центра, нормованого на розмір цілі, виведено параметри з `results/eda/recommended_params.json`:

| Сенсор | Канали | `max_frame_gap` | `frame_stride` |
|---|---:|---:|---:|
| VIS | 16 | 23 | 4 |
| NIR | 25 | 11 | 2 |
| RedNIR | 15 | 22 | 6 |

`max_frame_gap` — найбільший розрив між кадрами пари, за якого p90 нормованого зсуву ≤ 2.0. `frame_stride` — найменший розрив, за якого медіанний зсув ≥ 0.1.

**2. Компактний тренувальний сабсет і його обмеження.** Сирі HSI-архіви великі, а Google Drive обмежує квоту завантаження. Тому тренувальний сабсет зібрано з короткого вікна по 4 кадри на кожне відео (вікон може бути кілька) з кроком `frame_stride`. Бюджет — 4 ГБ на сенсор (`results/subset/plan_report.md`). За планом сабсету тренувальна частина містить:
- VIS: 163 відео, 1 268 кадрів;
- NIR: 92 відео, 508 кадрів;
- RedNIR: 55 відео, 1 160 кадрів.

Це в середньому 2–5 % кадрів кожного відео. Для валідації взято перші 60 кадрів 47 відео (VIS 23, NIR 14, RedNIR 10). Мала кількість кадрів на відео — головне вузьке місце даних: модель бачить переважно короткі пари кадрів, а не довгі послідовності.

**3. Стратегія тренування.** Одна спільна модель на три сенсори: ViPT заморожений, тренуються лише спектральний projector і CNN prompt adapter. Окремих моделей для кожного сенсора через обмеження часу й GPU не тренували, тому прямого порівняння «універсальна vs. окремі моделі» немає. Виправлення порівняно з першою версією:
- loss $2\,\mathcal{L}_{\text{GIoU}} + 5\,\mathcal{L}_{1} + 1\,\mathcal{L}_{\text{focal}}$, тож `score_map` теж отримує градієнт;
- prompt-голови на всіх 12 шарах ViT ініціалізовані нулями, тож навчання стартує з чистого ViPT;
- jitter центру й масштабу search-crop-у (center 3.0, scale 0.25, для NIR — 0.3);
- батчі групуються за сенсором і балансуються між сенсорами;
- розрив між кадрами пари обмежено `max_frame_gap` з EDA.

Тренування: 15 епох по 357 кроків, batch 8, AdamW lr 1e-4. `best.pt` вибирається за найкращим overall AUC на валідації.

**4. Результати `best.pt` (епоха 9) на валідаційних кліпах.**

| Сенсор | Кадри | AUC | DP@20 | Mean IoU |
|---|---:|---:|---:|---:|
| VIS | 1 380 | 0.8051 | 0.9543 | 0.8050 |
| NIR | 840 | 0.7688 | 0.9405 | 0.7685 |
| RedNIR | 584 | 0.8304 | 0.9366 | 0.8301 |
| **Overall** | **2 804** | **0.7995** | **0.9465** | **0.7993** |

![Universal model training curves](photos_for_readme/universal_training_curves.png)

![Universal model per-sensor metrics](photos_for_readme/universal_per_sensor_metrics.png)

**5. Прогін на валідаційній частині змагання.** Валідаційна частина HOT2026 на Kaggle містить 75 відео (40 VIS, 22 NIR, 13 RedNIR, 26 860 кадрів). Для кожного відео відомий лише перший bbox (`init_rect`), тож оцінка можлива тільки сабмітом на Kaggle. Інференс запускався в Kaggle-ноутбуці `kaggle/submit_universal/` на GPU з `best.pt`. Архіви відео завантажуються зі спільного Google Drive організаторів.

| Сенсор | Відео | Протрекано моделлю |
|---|---:|---:|
| VIS | 40 | 22 |
| NIR | 22 | 22 |
| RedNIR | 13 | 13 |
| **Разом** | **75** | **57** |

Решта 18 VIS-архівів упиралися в добову квоту завантаження Google Drive (`downloadQuotaExceeded`). Щоб сабміт лишався валідним, для цих відео на всіх кадрах записано початковий bbox (`init_rect`), тобто модель їх не трекала. Сабміт проходить усі перевірки формату (26 860 рядків, скінченні значення, ширина й висота > 0, перший кадр = `init_rect`) і отримав **0.40923** на Kaggle public leaderboard. Для порівняння, статичний baseline (`init_rect` на всіх 75 відео) має 0.12264. Цей скор, імовірно, занижує якість моделі: 18 з 75 відео (24 %) не протрекані, і для них стоїть статична рамка.

Щоб оцінити повний сабміт без статичних рамок, для цих 18 VIS-відео ми підставили предикти SAMURAI з нашого попереднього сабміту (SAMURAI base_plus на false-color кадрах). Решта 57 відео лишилися від універсальної моделі. Файл `submission_universal.csv` отримав **0.53017**. Це скор комбінації двох трекерів, а не чистої універсальної моделі.

| Сабміт | 57 відео | 18 VIS-відео | Kaggle public |
|---|---|---|---:|
| Статичний baseline | `init_rect` | `init_rect` | 0.12264 |
| Universal + `init_rect` | універсальна модель | `init_rect` | 0.40923 |
| `submission_universal.csv` | універсальна модель | SAMURAI | 0.53017 |
| SAMURAI | SAMURAI | SAMURAI | 0.62364 |

**Навчена vs ненавчена модель на одному відео.** Скрипт `scripts/cnn-adapter/compare_universal_video.py` трекає одне відео двічі: з нульовими адаптерами (чистий заморожений ViPT на початковій проєкції каналів) і з `best.pt`. Ліворуч ненавчена модель (червона рамка), праворуч навчена (синя), зелена рамка — ground truth. Валідаційні відео зі спільного Google Drive в момент запуску були заблоковані квотою, тому використано локальне `automobile4` (VIS, 201 кадр, CPU). Воно належить до тренувального спліту: модель бачила з нього 8 кадрів (два 4-кадрові вікна на початку й у кінці), решта 193 кадри в тренуванні не використовувались.

| `automobile4` | AUC | DP@20 | Mean IoU |
|---|---:|---:|---:|
| Нульові адаптери | 0.5393 | 0.7164 | 0.5379 |
| Навчена `best.pt` | 0.5394 | 0.7264 | 0.5380 |

![Untrained vs trained universal model on automobile4](photos_for_readme/universal_vs_untrained.gif)

На цьому відео навчання майже нічого не змінило: AUC і IoU однакові, DP@20 вищий на 0.01. Обидві моделі в середині відео перескакують на сусідній автомобіль. Ваги projector-а й prompt-голів після навчання відрізняються від початкових лише на ~0.01–0.04, тож вплив адаптерів на вихід ViPT невеликий. Окремої оцінки нульових адаптерів на наших 47 валідаційних відео ми не запускали, тому внесок навчання у валідаційний AUC 0.7995 не виміряний.

**Рання модель vs універсальна модель.** Обидві моделі запускались на тому самому `automobile4` (VIS, 201 кадр, CPU) з ненавченими і навченими адаптерами. Графіки будує `scripts/cnn-adapter/plot_mini_vs_universal.py` з покадрових `predictions.csv` обох експериментів. Рання модель — лише VIS, 2 тренувальні відео, 5 епох, без валідації (див. «Перевірені результати HSI» вище).

![Early vs universal: metrics on automobile4](photos_for_readme/mini_vs_universal_metrics.png)

Навчання ранніх адаптерів приблизно подвоїло метрики (AUC 0.0377 → 0.0702), але абсолютний рівень лишився дуже низьким. В універсальному пайплайні вже ненавчена модель має AUC 0.5393. Обидва стовпчики «untrained» — моделі з нульовими адаптерами, тож стрибок 0.04 → 0.54 дали зміни пайплайна інференсу, а не навчання.

**Відео: рання модель (5 епох) vs універсальна (`best.pt`).** Ліворуч рання модель (червона рамка), праворуч універсальна (синя), зелена рамка — ground truth. Рендер з покадрових передбачень: `scripts/cnn-adapter/render_prediction_comparison.py`.

![Early vs universal tracking on automobile4](photos_for_readme/early_vs_universal.gif)

![Early vs universal: IoU per frame](photos_for_readme/mini_vs_universal_iou_per_frame.png)

IoU по кадрах показує, де саме губиться ціль. Рання модель втрачає автомобіль приблизно на 30-му кадрі (ненавчена — вже на ~12-му). Універсальна модель тримає ціль з IoU ~0.8 до ~125-го кадру, потім перескакує на сусідній автомобіль і з ~148-го кадру повністю втрачає ціль. Трикутники позначають 8 кадрів `automobile4`, які універсальна модель бачила в тренуванні.

![Early vs universal: success and precision plots](photos_for_readme/mini_vs_universal_success_precision.png)

Success і precision криві: пунктир — рання модель, суцільна лінія — універсальна. Криві універсальної моделі з навченими і ненавченими адаптерами майже збігаються.

![Early vs universal: training setup](photos_for_readme/mini_vs_universal_setup.png)

Масштаб тренування (логарифмічна вісь): 2 → 310 відео, 1 → 3 сенсори, 7 140 → 42 840 тренувальних прикладів (кроки × batch). Рання модель не мала валідації, а універсальна валідувалась на 2 804 кадрах після кожної епохи.

**6. Висновки та обмеження.**
- Тренування збіжне: `mean_loss` 0.8829 → 0.5840 за 15 епох.
- Після епохи 9 валідаційний AUC падає, тобто є помірне перенавчання. Вибір `best.pt` за валідацією дає +0.0153 overall AUC (0.7995 проти 0.7842 на епосі 15) і +0.0408 NIR AUC (0.7688 проти 0.7280).
- Внутрішня валідація — 60-кадрові кліпи з початку відео, а відео змагання мають 92–764 кадри (медіана 306). Короткі 4-кадрові тренувальні вікна не вчать відновлюватися після drift на довгих послідовностях, тож на повних відео очікувано нижча якість.
- Нові об'єкти, сцени й оклюзії, яких не було в тренуванні, теж знижують якість поза внутрішньою валідацією.

## Запуск HSI pipeline

### Дані

Кожна HSI sequence має містити одноканальні мозаїки `.png`, `.tif` або `.tiff` та файл `groundtruth_rect.txt` з одним рядком `x y width height` на кадр. Для inference на validation sequence потрібен `init_rect.txt` із початковим bbox. Trainer рекурсивно шукає sequence folders усередині `--data`.

HOT2026 поширюють організатори окремо. Перевір умови змагання перед використанням або передаванням даних; не коміть датасет у цей репозиторій.

### Середовище та залежності

Основний пакет вимагає Python 3.11+ (`pyproject.toml`):

```bash
make setup
source .venv/bin/activate
python -m pip install -e .
python -m pip install torch  # вибрати сумісну CPU/CUDA збірку на pytorch.org
pytest
```

Інтеграція з upstream ViPT має окремі залежності. Для локального CPU-режиму створи середовище, клонув upstream checkout і встанови pinned CPU dependencies:

```bash
conda create -n vipt python=3.7 -y
conda activate vipt
git clone https://github.com/jiawen-zhu/ViPT.git third_party/ViPT
python -m pip install -r requirements-vipt-cpu.txt
python scripts/cnn-adapter/patch_vipt_hsi.py
```

Для Colab `requirements-vipt-colab.txt` навмисно не перевстановлює PyTorch. Обери GPU runtime, встанови Colab requirements, клонуй upstream ViPT у `third_party/ViPT`, поклади `ViPT_deep_rgbt.pth` у `third_party/ViPT/models/` і запусти patcher:

```bash
python -m pip install -r requirements-vipt-colab.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
git clone https://github.com/jiawen-zhu/ViPT.git third_party/ViPT
python scripts/cnn-adapter/patch_vipt_hsi.py
```

CUDA check має показати `True`. Не запускай `third_party/ViPT/install_vipt.sh` у Colab GPU runtime: він може замінити CUDA-сумісний PyTorch. Upstream ViPT старий; patcher додає HSI external prompts і compatibility fixes, але різні версії Python/PyTorch можуть вимагати додаткового налагодження.

### Навчити адаптери

```bash
python scripts/cnn-adapter/train_hsi_adapters.py \
	--data /path/to/HOT2026/training/HSI-VIS \
	--sensor VIS \
	--base-checkpoint third_party/ViPT/models/ViPT_deep_rgbt.pth \
	--epochs 5 \
	--device auto \
	--output-dir results/full-model/hot10_VIS/training
```

Для pipeline smoke test використовуй `--max-steps 1`; це не повноцінне навчання. Повний запуск записує `adapter_latest.pth` і `training_history.json` у `--output-dir`, а також оновлює локальні `models/hsi_adapters/`. Smoke-режим не перезаписує останні повні ваги. За замовчуванням кожен тренувальний запуск починає з base ViPT checkpoint; resume optimizer state не реалізований.

### Запустити tracker та оцінити

У test mode перший GT bbox лише ініціалізує tracker; решту GT застосовано після передбачень для оцінювання:

```bash
python scripts/cnn-adapter/run_hsi_vipt.py \
	--data /path/to/labeled_sequence \
	--sensor VIS \
	--test-data \
	--adapter-checkpoint models/hsi_adapters/adapter_latest.pth \
	--output-dir results/full-model/example_VIS/test \
	--device auto
```

Для validation sequence з одним `init_rect.txt`:

```bash
python scripts/cnn-adapter/run_hsi_vipt.py \
	--data /path/to/validation_sequence \
	--sensor VIS \
	--validation-data \
	--adapter-checkpoint models/hsi_adapters/adapter_latest.pth \
	--output-dir results/full-model/example_VIS/validation \
	--device auto
```

Test mode зберігає `tracking.mp4`, `predictions.csv`, `metrics.json`, `success_plot.png` та `precision_plot.png`. Validation mode без повного GT не рахує метрики точності. Якщо `--adapter-checkpoint` не вказаний, inference шукає `models/hsi_adapters/adapter_latest.pth`.

## EDA

У проєкті два незалежні аналізи даних. Обидва відтворюються однією командою `make eda` (спершу `make setup`).

| | EDA анотацій | EDA даних з Drive |
|---|---|---|
| Автор | Тетяна | Богдан |
| Що аналізує | статистика анотацій, рух цілі, складні відео | розміри цілей, рух на різних gap, діапазони значень HSI, параметри для тренування |
| Вхід | `data/2026training.csv` (з Kaggle) | `results/inventory/` (інвентаризація HOT2026, `docs/data_inventory.md`) |
| Скрипти | `scripts/eda_annotations/` | `scripts/eda/run_eda.py`, `scripts/splits/make_splits.py` |
| Вихід | `results/eda_annotations/` | `results/eda/`, `results/splits/` |
| Split | довідковий train/val 80/20 | **основний** train/val/test |

**Основний split — `results/splits/`** (train/val/test). Він використовує update-версії відео замість training, групує відео з однаковою назвою в усіх сенсорах в одну частину і стратифікує за походженням (WHISPERS 2023/2024, HOT2026). Перевірки записані в `results/splits/split_report.md`. Split у `scripts/eda_annotations/` — довідковий.

## Скрипти

| Шлях | Призначення |
|---|---|
| `scripts/cnn-adapter/patch_vipt_hsi.py` | Підготовка upstream ViPT до HSI prompts; викликає CPU compatibility patch і змінює transformer forward path. |
| `scripts/cnn-adapter/train_hsi_adapters.py` | CLI навчання spectral projector і CNN prompt adapter. |
| `scripts/cnn-adapter/run_hsi_vipt.py` | HSI tracking у validation/test режимах; експортує відео, передбачення, метрики та криві. |
| `scripts/cnn-adapter/visualize_cnn_prompts.py` | Pseudo-RGB та prompt activation diagnostics; activation maps самі по собі не є learned attention. |
| `scripts/preprocessing-layer/diagnose_hsi_data.py` | Перевірка мозаїки, X2Cube, кількості каналів, bbox та парних false-color кадрів. |
| `scripts/projector/visualize_spectral_projection.py` | Рендер spectral projection у pseudo-RGB відео та JSON diagnostics. |
| `scripts/vipt_init-false-color/inspect_vipt.py` | Звіт про upstream checkout, конфігурації, checkpoint і Python runtime. |
| `scripts/vipt_init-false-color/patch_vipt_cpu.py` | CPU/device compatibility patch для upstream ViPT; використовується HSI patcher-ом. |
| `scripts/vipt_init-false-color/preview_init_frame.py` | Перший кадр false-color sequence з початковою bbox. |
| `scripts/vipt_init-false-color/run_vipt.py` | Окремий RGB/false-color ViPT runner, не HSI adapter pipeline. |
| `scripts/samurai_baseline_scripts/install_samurai.sh` | Встановлення окремого SAMURAI false-color baseline. |
| `scripts/samurai_baseline_scripts/run_samurai.py` | SAMURAI tracking на JPG false-color sequence. |
| `scripts/demo_plots.py` | Демонстрація графіків на штучних bbox, не результат реального експерименту. |

## Структура репозиторію

| Каталог | Вміст |
|---|---|
| `config/` | YAML-конфігурація шляхів, сенсорів, моделі та метрик. |
| `data/` | Локальні HOT2026 sequence, архіви й проміжні дані; дані не комітяться. |
| `docs/` | Proposal PDF, правила внеску, матеріали постера та презентації. |
| `models/` | Локальні HSI adapter checkpoints; ваги виключені з Git. |
| `notebooks/` | `01_data_and_preprocessing.ipynb` для огляду даних; `02_hsi_adapter_training.ipynb` для тренування та короткого inference. |
| `photos_for_readme/` | Копії figure-ів і короткий GIF, доступні GitHub README. |
| `results/` | CNN diagnostics, projector/convolution experiments, HSI full-model, RGB smoke runs, метрики та visualizations. Більшість generated artifacts ігнорується Git. |
| `scripts/` | CLI та experiment helper scripts, описані вище. |
| `src/hsi_tracking/` | Повторно використовуваний код: `data/` (loader/X2Cube), `models/` (projector/adapter/tracker), training, evaluation, visualization, config та baselines. |
| `tests/` | Unit tests для конфігурації, датасету, метрик, projector, prompt adapter та visualization. |
| `third_party/ViPT/` | Окремо завантажений upstream ViPT checkout; сторонній код і ваги не є вмістом цього проєкту для Git. |

Ключові модулі `src/hsi_tracking/`:

| Файл | Призначення |
|---|---|
| `data/x2cube.py` | Sensor specs, перетворення mosaic→cube та вибір спектральних каналів. |
| `data/dataset.py` | Завантаження HSI sequence, bbox annotations та optional false-color frames. |
| `models/spectral_projector.py` | Sensor-specific 1×1 convolution від HSI каналів до трьох pseudo-RGB каналів. |
| `models/prompt_adapter.py` | CNN residual adapter і prompt heads для ViPT transformer layers. |
| `models/tracker.py` | Заморожений ViPT плюс trainable adapters, checkpoint I/O та sequence tracking. |
| `training.py` | Sequence discovery, adjacent-frame pair dataset, loss, optimizer і artifact saving. |
| `evaluation.py` | IoU, center error, success/AUC і precision/DP@20. |
| `visualization.py` | Tracking plots і початкові кадри з bbox. |
| `baselines.py` | Допоміжні static-box/false-color baseline entry points. |
| `config.py` | YAML configuration loading. |

Додаткові довідки: [project proposal](docs/proposal/README.md), [data layout](data/README.md), [model artifacts](models/README.md), [notebooks](notebooks/README.md), [experiments](results/experiments.md), [contribution rules](docs/CONTRIBUTING.md). Файли кореня: `pyproject.toml` — пакет і pytest/ruff конфігурація; `Makefile` — setup/lint/test; `requirements*.txt` — залежності для основного пакета, локального ViPT CPU та Colab GPU; `LICENSE` — ліцензія цього репозиторію. `Miniforge3.sh`, якщо присутній локально, є installer-файлом, а не частиною tracker pipeline.

## Окрема RGB/false-color демонстрація

`results/runs/ball_test/metrics.json` містить 625-кадровий CPU smoke test: звичайний RGB кадр дублювався у два RGB входи ViPT. Його AUC — 0.6896, DP@20 — 0.9552. Це не HSI tracking і результат не можна напряму порівнювати з HSI-ViPT. `results/runs/doll3_validation/` має 370-кадровий initialization-only validation run без повного GT, тому accuracy metrics відсутні.

## Обмеження та наступні перевірки

- Документовано лише одну held-out HSI sequence; потрібне оцінювання на більшій validation вибірці.
- Пошуковий crop у навчанні центрується за GT попереднього кадру; модель не тренується на накопичених власних помилках tracker-а. Це може сприяти drift на схожі об'єкти.
- Немає cross-validation, validation loop, early stopping, scheduler, optimizer resume або AMP.
- HSI prompt pipeline — адаптація RGB-T ViPT, не офіційна HSI модель чи HSI checkpoint.
- Перевіряй умови HOT2026 і ліцензії upstream ViPT/SAMURAI перед розповсюдженням даних, ваг або стороннього коду.

Для розробки: `make lint` і `make test`. Перед повним запуском перевір дані та checkpoint; для початкової перевірки pipeline використовуй `--max-steps 1`.
