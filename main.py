# =============================================================
# BIO-04: Gait Dynamics & Fall Detection
# Author: Jaylo Polidario
# Course: Computer Programming 1 | AY 2026
# Dataset: Fall Detection Accelerometer Data
#          (harnoor343, Kaggle)
# Unique Filter: Folder-Name Activity Classification
#                Fall (freeFall, runFall, walkFall) vs
#                Non-Fall (downSit, runSit, walkSit)
#                derived at runtime from directory structure
# Primary Derived Variable: Signal Magnitude Vector (SMV)
#                SMV = sqrt(AccX^2 + AccY^2 + AccZ^2)
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import plotly.graph_objects as go
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# ── Directory Setup ──────────────────────────────────────────
os.makedirs('data',    exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# ── Activity type mapping ─────────────────────────────────────
FALL_FOLDERS    = ['freeFall', 'runFall', 'walkFall']
NONFAL_FOLDERS  = ['downSit',  'runSit',  'walkSit']
ALL_FOLDERS     = FALL_FOLDERS + NONFAL_FOLDERS

KEY_COLS = ['SMV', 'AccelerationX', 'AccelerationY',
            'AccelerationZ']


class GaitFallPipeline:
    """
    Object-Oriented Python pipeline for automated ingestion,
    cleaning, statistical analysis, and visualization of
    wearable accelerometer gait and fall detection telemetry.
    Analyzes Signal Magnitude Vector (SMV) dynamics across
    Fall and Non-Fall activity groups derived at runtime from
    the dataset's directory structure.
    """

    def __init__(self, base_dir: str):
        self.base_dir  = base_dir
        self.df_raw    = None
        self.df_clean  = None
        self.df_fall   = None
        self.df_nonfal = None
        self.stats     = {}

    # =========================================================
    # MODULE 1 — DATA INGESTION
    # =========================================================
    def ingest(self) -> pd.DataFrame:
        """
        Walks all 6 activity subfolders, reads each semicolon-
        delimited CSV with sep=';', concatenates into a single
        DataFrame, and applies the unique programmatic filter:
        runtime directory-name classification into Fall and
        Non-Fall groups.
        Fall    : freeFall, runFall, walkFall
        Non-Fall: downSit, runSit, walkSit
        Derives SMV = sqrt(AccX^2 + AccY^2 + AccZ^2) as the
        primary scalar kinematic variable.
        """
        print("[INGESTION] Starting data ingestion...")
        print(f"[INGESTION] Base directory: {self.base_dir}")

        all_dfs = []
        file_counts = {}

        for folder in ALL_FOLDERS:
            folder_path = os.path.join(self.base_dir, folder)
            if not os.path.exists(folder_path):
                print(f"[INGESTION] Skipping missing: {folder}")
                continue

            csv_files = sorted(
                glob.glob(
                    os.path.join(folder_path, '*.csv')
                )
            )
            file_counts[folder] = len(csv_files)
            print(f"[INGESTION] {folder}: {len(csv_files)} files")

            for fpath in csv_files:
                try:
                    df_f = pd.read_csv(
                        fpath, sep=';',
                        engine='python',
                        on_bad_lines='skip'
                    )
                    df_f['ActivityType'] = folder
                    df_f['FallGroup'] = (
                        'Fall' if folder in FALL_FOLDERS
                        else 'NonFall'
                    )
                    all_dfs.append(df_f)
                except Exception as e:
                    print(f"[INGESTION] Skip {fpath}: {e}")

        if not all_dfs:
            raise RuntimeError("No CSV files found. "
                               "Check base_dir path.")

        df = pd.concat(all_dfs, ignore_index=True)
        print(f"[INGESTION] Total rows loaded  : {len(df):,}")
        print(f"[INGESTION] Columns            : "
              f"{list(df.columns)}")

        # Rename acceleration columns
        rename_map = {}
        for col in df.columns:
            cl = col.strip().lower()
            if cl == 'accelerationx':
                rename_map[col] = 'AccelerationX'
            elif cl == 'accelerationy':
                rename_map[col] = 'AccelerationY'
            elif cl == 'accelerationz':
                rename_map[col] = 'AccelerationZ'
            elif cl == 'timestamp':
                rename_map[col] = 'Timestamp'
            elif cl == 'label':
                rename_map[col] = 'Label'
        df.rename(columns=rename_map, inplace=True)

        # Coerce acceleration axes to numeric
        for col in ['AccelerationX', 'AccelerationY',
                    'AccelerationZ']:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col], errors='coerce'
                )

        # ── Derived Variable: SMV ─────────────────────────────
        # Signal Magnitude Vector — the standard scalar
        # biomedical summary of tri-axial accelerometer data.
        # Fall events produce characteristic high-SMV impact
        # spikes; normal ADL gait produces lower, structured SMV.
        df['SMV'] = np.sqrt(
            df['AccelerationX']**2 +
            df['AccelerationY']**2 +
            df['AccelerationZ']**2
        )

        fall_n   = (df['FallGroup'] == 'Fall').sum()
        nonfal_n = (df['FallGroup'] == 'NonFall').sum()
        print(f"[INGESTION] Fall records       : {fall_n:,}")
        print(f"[INGESTION] Non-Fall records   : {nonfal_n:,}")

        for folder in ALL_FOLDERS:
            n = (df['ActivityType'] == folder).sum()
            print(f"[INGESTION]   {folder:<12}: {n:,}")

        self.df_raw = df.reset_index(drop=True)
        self.df_raw.to_csv(
            'data/dataset_original.csv', index=False
        )
        print("[INGESTION] Saved: data/dataset_original.csv")
        print("[INGESTION] Complete.")

        return self.df_raw

    # =========================================================
    # MODULE 2 — AUTOMATED CLEANING
    # =========================================================
    def clean(self) -> pd.DataFrame:
        """
        Performs automated data cleaning:
        - Removes duplicate records
        - Physical range validation (NaN-safe)
        - Removes NaN rows on primary axes
        - Splits into Fall and Non-Fall groups
        """
        print("\n[CLEANING] Starting automated cleaning...")

        if self.df_raw is None:
            raise RuntimeError("No raw data. Run ingest() first.")

        df = self.df_raw.copy()
        initial_rows = len(df)

        try:
            # Step 1 — Remove duplicates
            dupes = df.duplicated().sum()
            df.drop_duplicates(inplace=True)
            print(f"[CLEANING] Duplicates removed  : {dupes:,}")

            # Step 2 — Physical range validation (NaN-safe)
            # Smartphone accelerometer range: ±16g (±156.8 m/s²)
            range_bounds = {
                'AccelerationX': (-20, 20),
                'AccelerationY': (-20, 20),
                'AccelerationZ': (-20, 20),
            }
            for col, (lo, hi) in range_bounds.items():
                if col in df.columns:
                    out_of_range = (
                        df[col].notna() &
                        ~df[col].between(lo, hi)
                    )
                    df = df[~out_of_range]

            # Step 3 — Drop NaN on primary axes
            before_drop = len(df)
            df.dropna(
                subset=['AccelerationX', 'AccelerationY',
                        'AccelerationZ'],
                inplace=True
            )
            print(f"[CLEANING] NaN rows removed    : "
                  f"{before_drop - len(df):,}")

            # Step 4 — Recompute SMV on clean data
            df['SMV'] = np.sqrt(
                df['AccelerationX']**2 +
                df['AccelerationY']**2 +
                df['AccelerationZ']**2
            )

            self.df_fall   = (
                df[df['FallGroup'] == 'Fall'].copy()
            )
            self.df_nonfal = (
                df[df['FallGroup'] == 'NonFall'].copy()
            )
            self.df_clean  = df.reset_index(drop=True)

            self.df_clean.to_csv(
                'data/dataset_cleaned.csv', index=False
            )

            print(f"[CLEANING] Initial rows        : "
                  f"{initial_rows:,}")
            print(f"[CLEANING] Final clean rows    : {len(df):,}")
            print(f"[CLEANING] Fall group rows     : "
                  f"{len(self.df_fall):,}")
            print(f"[CLEANING] Non-Fall group rows : "
                  f"{len(self.df_nonfal):,}")
            print(f"[CLEANING] SMV range           : "
                  f"{df['SMV'].min():.4f} to "
                  f"{df['SMV'].max():.4f} g")
            print("[CLEANING] Saved: data/dataset_cleaned.csv")

        except Exception as e:
            print(f"[CLEANING] ERROR — {e}")
            raise

        return self.df_clean

    # =========================================================
    # MODULE 2B — DATASET PROFILE
    # =========================================================
    def dataset_profile(self):
        """
        Generates a 3x3 dataset characterization figure.
        Saved to outputs/plot0_dataset_profile.png.
        """
        print("\n[PROFILE] Generating dataset profile...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            fig, axes = plt.subplots(3, 3, figsize=(16, 12))
            fig.suptitle(
                'Dataset Characterization — Gait Dynamics'
                ' & Fall Detection\n'
                'Accelerometer SMV Analysis | Fall vs Non-Fall',
                fontsize=14, fontweight='bold'
            )

            fn = len(self.df_fall)
            nn = len(self.df_nonfal)

            # Panel 1: Group distribution bar
            axes[0,0].bar(
                ['Fall', 'Non-Fall'], [fn, nn],
                color=['#E63946', '#457B9D'],
                edgecolor='white'
            )
            axes[0,0].set_title('Activity Group Distribution',
                                 fontweight='bold')
            axes[0,0].set_ylabel('Record Count')
            for i, v in enumerate([fn, nn]):
                axes[0,0].text(i, v + 100, f'{v:,}',
                                ha='center', fontsize=9)

            # Panel 2: SMV histogram
            axes[0,1].hist(
                self.df_clean['SMV'].dropna(), bins=80,
                color='#E9C46A', alpha=0.8,
                edgecolor='white'
            )
            axes[0,1].set_title('Signal Magnitude Vector (g)',
                                  fontweight='bold')

            # Panel 3: AccelerationX histogram
            axes[0,2].hist(
                self.df_clean['AccelerationX'].dropna(),
                bins=60, color='#2A9D8F', alpha=0.8,
                edgecolor='white'
            )
            axes[0,2].set_title('Acceleration X (g)',
                                  fontweight='bold')

            # Panel 4: AccelerationY histogram
            axes[1,0].hist(
                self.df_clean['AccelerationY'].dropna(),
                bins=60, color='#F4A261', alpha=0.8,
                edgecolor='white'
            )
            axes[1,0].set_title('Acceleration Y (g)',
                                  fontweight='bold')

            # Panel 5: AccelerationZ histogram
            axes[1,1].hist(
                self.df_clean['AccelerationZ'].dropna(),
                bins=60, color='#6D6875', alpha=0.8,
                edgecolor='white'
            )
            axes[1,1].set_title('Acceleration Z (g)',
                                  fontweight='bold')

            # Panel 6: Activity type counts
            act_counts = (
                self.df_clean['ActivityType']
                .value_counts().reindex(ALL_FOLDERS)
            )
            colors_act = (
                ['#E63946']*3 + ['#457B9D']*3
            )
            axes[1,2].barh(
                act_counts.index, act_counts.values,
                color=colors_act, edgecolor='white'
            )
            axes[1,2].set_title('Records by Activity Type',
                                  fontweight='bold')
            axes[1,2].invert_yaxis()

            # Panel 7: Class balance pie
            axes[2,0].pie(
                [fn, nn],
                labels=['Fall', 'Non-Fall'],
                colors=['#E63946', '#457B9D'],
                autopct='%1.1f%%', startangle=90
            )
            axes[2,0].set_title('Class Balance (%)',
                                  fontweight='bold')

            # Panel 8: SMV boxplot by group
            bp = axes[2,1].boxplot(
                [self.df_fall['SMV'].dropna().to_numpy(),
                 self.df_nonfal['SMV'].dropna().to_numpy()],
                labels=['Fall', 'Non-Fall'],
                patch_artist=True
            )
            bp['boxes'][0].set_facecolor('#E63946')
            bp['boxes'][1].set_facecolor('#457B9D')
            axes[2,1].set_title('SMV Spread by Group',
                                  fontweight='bold')
            axes[2,1].set_ylabel('SMV (g)')

            # Panel 9: AccX vs AccZ scatter overview
            sample = self.df_clean.sample(
                min(3000, len(self.df_clean)), random_state=42
            )
            for grp, col in [('Fall',    '#E63946'),
                              ('NonFall', '#457B9D')]:
                sub = sample[sample['FallGroup'] == grp]
                axes[2,2].scatter(
                    sub['AccelerationX'],
                    sub['AccelerationZ'],
                    color=col, alpha=0.3, s=5,
                    label=grp
                )
            axes[2,2].set_title('AccX vs AccZ Overview',
                                  fontweight='bold')
            axes[2,2].set_xlabel('Acceleration X (g)')
            axes[2,2].set_ylabel('Acceleration Z (g)')
            axes[2,2].legend(fontsize=8)

            plt.tight_layout()
            plt.savefig('outputs/plot0_dataset_profile.png',
                         dpi=150)
            plt.close()
            print("[PROFILE] Saved: plot0_dataset_profile.png")

        except Exception as e:
            print(f"[PROFILE] ERROR — {e}")
            raise

    # =========================================================
    # MODULE 3 — STATISTICAL ANALYTICS
    # =========================================================
    def analyze(self) -> dict:
        """
        Computes full engineering-grade analytics:
        - Descriptive Statistics + Kurtosis (NumPy)
        - Pearson Correlation Matrix
        - Dual Outlier Detection: IQR + Z-score
        - SPC Limits on SMV (fall impact threshold)
        - Rolling mean of SMV (temporal dynamics)
        """
        print("\n[ANALYSIS] Starting statistical analytics...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            key_cols = [
                c for c in KEY_COLS
                if c in self.df_clean.columns
            ]

            # ── Descriptive Statistics + Kurtosis ────────────
            for group_name, group_df in [
                ('Fall',    self.df_fall),
                ('NonFall', self.df_nonfal)
            ]:
                group_stats = {}
                for col in key_cols:
                    arr = group_df[col].dropna().to_numpy()
                    if len(arr) == 0:
                        continue
                    s = pd.Series(arr)
                    group_stats[col] = {
                        'mean'    : float(np.mean(arr)),
                        'median'  : float(np.median(arr)),
                        'std'     : float(np.std(arr)),
                        'var'     : float(np.var(arr)),
                        'min'     : float(np.min(arr)),
                        'max'     : float(np.max(arr)),
                        'skew'    : float(s.skew()),
                        'kurtosis': float(s.kurtosis()),
                        'n'       : int(len(arr))
                    }
                self.stats[group_name] = group_stats

            print("\n[ANALYSIS] SMV — Descriptive Stats:")
            for group in ['Fall', 'NonFall']:
                t = self.stats[group].get('SMV', {})
                print(f"\n  [{group}]")
                print(f"  N        : {t.get('n',0):,}")
                print(f"  Mean SMV : {t.get('mean',0):.4f} g")
                print(f"  Median   : {t.get('median',0):.4f} g")
                print(f"  Std      : {t.get('std',0):.4f}")
                print(f"  Var      : {t.get('var',0):.4f}")
                print(f"  Skew     : {t.get('skew',0):.4f}")
                print(f"  Kurtosis : {t.get('kurtosis',0):.4f}")
                print(f"  Max SMV  : {t.get('max',0):.4f} g")

            # ── Pearson Correlation ───────────────────────────
            corr_matrix = {}
            for col in key_cols:
                corr_matrix[col] = {}
                for col2 in key_cols:
                    try:
                        a1 = (
                            self.df_clean[col].dropna()
                            .to_numpy()
                        )
                        a2 = (
                            self.df_clean[col2].dropna()
                            .to_numpy()
                        )
                        n  = min(len(a1), len(a2))
                        r  = float(
                            np.corrcoef(a1[:n], a2[:n])[0, 1]
                        )
                        corr_matrix[col][col2] = round(r, 4)
                    except Exception:
                        corr_matrix[col][col2] = None

            self.stats['correlation'] = corr_matrix

            print("\n[ANALYSIS] Pearson Correlations with SMV:")
            for col in key_cols:
                if col != 'SMV':
                    r = corr_matrix.get('SMV', {}).get(col)
                    if r is not None:
                        print(f"  r(SMV, {col:<20}): {r:+.4f}")

            # ── Dual Outlier Detection ────────────────────────
            iqr_counts    = {}
            zscore_counts = {}

            for col in key_cols:
                arr = self.df_clean[col].dropna().to_numpy()
                if len(arr) == 0:
                    continue
                q1  = np.percentile(arr, 25)
                q3  = np.percentile(arr, 75)
                iqr = q3 - q1
                iqr_counts[col] = int(np.sum(
                    (arr < q1 - 1.5*iqr) |
                    (arr > q3 + 1.5*iqr)
                ))
                std = np.std(arr)
                if std > 0:
                    zscore_counts[col] = int(np.sum(
                        np.abs((arr - np.mean(arr)) / std) > 3
                    ))
                else:
                    zscore_counts[col] = 0

            self.stats['outliers_iqr']    = iqr_counts
            self.stats['outliers_zscore'] = zscore_counts

            print("\n[ANALYSIS] Dual Outlier Detection:")
            print(f"  {'Column':<22} {'IQR':>6} {'IQR%':>7}"
                  f" {'Z-score':>8} {'Z%':>7}")
            print("  " + "-" * 54)
            n_total = len(self.df_clean)
            for col in key_cols:
                ic = iqr_counts.get(col, 0)
                zc = zscore_counts.get(col, 0)
                ip = ic / n_total * 100
                zp = zc / n_total * 100
                print(f"  {col:<22} {ic:>6,} {ip:>6.2f}%"
                      f" {zc:>8,} {zp:>6.2f}%")

            # ── SPC Limits on SMV ─────────────────────────────
            arr_smv = self.df_clean['SMV'].dropna().to_numpy()
            mu      = float(np.mean(arr_smv))
            sigma   = float(np.std(arr_smv))
            ucl     = mu + 3 * sigma
            lcl     = max(0.0, mu - 3 * sigma)
            n_above = int(np.sum(arr_smv > ucl))
            n_below = int(np.sum(arr_smv < lcl))
            pct_ooc = (n_above + n_below) / len(arr_smv) * 100

            self.stats['spc'] = {
                'mean': mu, 'std': sigma,
                'UCL': ucl, 'LCL': lcl,
                'n_above_ucl': n_above,
                'n_below_lcl': n_below,
                'pct_out_of_control': pct_ooc
            }

            print("\n[ANALYSIS] SPC Limits — SMV:")
            print(f"  Mean (μ)         : {mu:.4f} g")
            print(f"  Std  (σ)         : {sigma:.4f}")
            print(f"  UCL  (μ + 3σ)    : {ucl:.4f} g")
            print(f"  LCL  (μ − 3σ)    : {lcl:.4f} g")
            print(f"  Points above UCL : {n_above:,}")
            print(f"  Points below LCL : {n_below:,}")
            print(f"  Out-of-control % : {pct_ooc:.2f}%")

            # ── Rolling Mean of SMV ───────────────────────────
            window = 50
            arr_series = pd.Series(arr_smv)
            roll_mean  = arr_series.rolling(window).mean()

            self.stats['rolling'] = {
                'mean_overall': float(roll_mean.dropna().mean()),
                'mean_max'    : float(roll_mean.dropna().max()),
                'mean_min'    : float(roll_mean.dropna().min()),
                'std_overall' : float(roll_mean.dropna().std()),
                'window'      : window,
            }

            print(f"\n[ANALYSIS] Rolling Statistics"
                  f" (window={window}):")
            for k, v in self.stats['rolling'].items():
                if k != 'window':
                    print(f"  {k:<18}: {v:.4f} g")

            print("\n[ANALYSIS] Complete.")

        except Exception as e:
            print(f"[ANALYSIS] ERROR — {e}")
            raise

        return self.stats

    # =========================================================
    # MODULE 4 — STATIC VISUALIZATIONS
    # =========================================================
    def visualize(self):
        """
        Generates 4 static publication-quality plots:
        1. Histogram  — SMV distribution by Fall vs Non-Fall
        2. Scatter    — AccX vs AccZ colored by SMV magnitude
        3. Heatmap    — Pearson correlation matrix
        4. Violin     — SMV by all 6 activity types
        """
        print("\n[VISUALIZATION] Generating static plots...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            spc = self.stats.get('spc', {})

            # ── Plot 1: SMV Histogram ─────────────────────────
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.hist(
                self.df_fall['SMV'].dropna(), bins=80,
                alpha=0.7, color='#E63946',
                label='Fall', edgecolor='white'
            )
            ax.hist(
                self.df_nonfal['SMV'].dropna(), bins=80,
                alpha=0.7, color='#457B9D',
                label='Non-Fall', edgecolor='white'
            )
            if spc:
                ax.axvline(
                    spc['UCL'], color='darkred',
                    linestyle='--', linewidth=1.5,
                    label=f"UCL ({spc['UCL']:.2f} g)"
                )
            ax.set_title(
                'Distribution of Signal Magnitude Vector'
                ' by Activity Group\n'
                'Accelerometer Fall Detection Dataset',
                fontsize=13, fontweight='bold'
            )
            ax.set_xlabel('SMV (g)')
            ax.set_ylabel('Frequency')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig('outputs/plot1_smv_histogram.png',
                         dpi=150)
            plt.close()
            print("[VISUALIZATION] Saved: plot1_smv_histogram.png")

            # ── Plot 2: AccX vs AccZ Scatter ──────────────────
            sample = self.df_clean.dropna(
                subset=['AccelerationX', 'AccelerationZ', 'SMV']
            ).sample(
                min(8000, len(self.df_clean)), random_state=42
            )
            fig, ax = plt.subplots(figsize=(10, 7))
            sc = ax.scatter(
                sample['AccelerationX'],
                sample['AccelerationZ'],
                c=sample['SMV'],
                cmap='plasma', alpha=0.4, s=8
            )
            plt.colorbar(sc, ax=ax, label='SMV (g)')
            if spc:
                # Draw SMV threshold circle (conceptual)
                theta = np.linspace(0, 2*np.pi, 300)
                r_ucl = spc['UCL'] / np.sqrt(3)
                ax.plot(
                    r_ucl * np.cos(theta),
                    r_ucl * np.sin(theta),
                    'r--', linewidth=1.2,
                    label=f'UCL projection ({spc["UCL"]:.2f} g)'
                )
            ax.set_title(
                'Acceleration X vs Z — Colored by SMV\n'
                'Fall Detection Accelerometer Dataset',
                fontsize=12, fontweight='bold'
            )
            ax.set_xlabel('Acceleration X (g)')
            ax.set_ylabel('Acceleration Z (g)')
            ax.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(
                'outputs/plot2_scatter_accxz.png', dpi=150
            )
            plt.close()
            print("[VISUALIZATION] Saved: plot2_scatter_accxz.png")

            # ── Plot 3: Pearson Correlation Heatmap ───────────
            if 'correlation' in self.stats:
                corr_df = pd.DataFrame(
                    self.stats['correlation']
                )
                fig, ax = plt.subplots(figsize=(7, 6))
                im = ax.imshow(
                    corr_df.values, cmap='coolwarm',
                    vmin=-1, vmax=1
                )
                plt.colorbar(im, ax=ax, label='Pearson r')
                ax.set_xticks(range(len(corr_df.columns)))
                ax.set_yticks(range(len(corr_df.index)))
                ax.set_xticklabels(
                    corr_df.columns, rotation=45,
                    ha='right', fontsize=9
                )
                ax.set_yticklabels(corr_df.index, fontsize=9)
                for i in range(len(corr_df)):
                    for j in range(len(corr_df.columns)):
                        ax.text(
                            j, i,
                            f"{corr_df.values[i,j]:.2f}",
                            ha='center', va='center',
                            fontsize=9, color='black'
                        )
                ax.set_title(
                    'Pearson Correlation Matrix\n'
                    'Fall Detection Accelerometer Dataset',
                    fontsize=12, fontweight='bold'
                )
                plt.tight_layout()
                plt.savefig(
                    'outputs/plot3_correlation_heatmap.png',
                    dpi=150
                )
                plt.close()
                print("[VISUALIZATION] Saved: "
                      "plot3_correlation_heatmap.png")

            # ── Plot 4: Violin — SMV by Activity Type ─────────
            act_data = []
            act_labels = []
            for act in ALL_FOLDERS:
                arr = (
                    self.df_clean[
                        self.df_clean['ActivityType'] == act
                    ]['SMV'].dropna().to_numpy()
                )
                if len(arr) >= 2:
                    act_data.append(arr)
                    act_labels.append(act)

            fig, ax = plt.subplots(figsize=(12, 6))
            colors_v = ['#E63946']*3 + ['#457B9D']*3

            if act_data:
                parts = ax.violinplot(
                    act_data,
                    positions=range(1, len(act_data)+1),
                    showmedians=True, showextrema=True
                )
                for j, pc in enumerate(parts['bodies']):
                    pc.set_facecolor(colors_v[j])
                    pc.set_alpha(0.7)
                for part in ['cmedians', 'cmins',
                              'cmaxes', 'cbars']:
                    parts[part].set_color('black')
                    parts[part].set_linewidth(1)

            if spc:
                ax.axhline(
                    spc['UCL'], color='darkred',
                    linestyle='--', linewidth=1.5,
                    label=f"UCL ({spc['UCL']:.2f} g)"
                )
            ax.set_xticks(range(1, len(act_labels)+1))
            ax.set_xticklabels(act_labels, rotation=20,
                                ha='right', fontsize=9)
            ax.set_title(
                'SMV Distribution by Activity Type\n'
                'Red = Fall Activities | Blue = Non-Fall'
                ' Activities | UCL Overlaid',
                fontsize=12, fontweight='bold'
            )
            ax.set_ylabel('Signal Magnitude Vector (g)')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig('outputs/plot4_violin_smv.png', dpi=150)
            plt.close()
            print("[VISUALIZATION] Saved: plot4_violin_smv.png")

        except Exception as e:
            print(f"[VISUALIZATION] ERROR — {e}")
            raise

        print("[VISUALIZATION] All static plots complete.")

    # =========================================================
    # MODULE 5 — ANIMATED VISUALIZATIONS
    # =========================================================
    def animate(self):
        """
        Generates 2 animated visualizations:
        1. Plotly — SMV distribution per activity type, one
           frame per activity (6 frames). Reveals the distinct
           SMV signature of each fall vs non-fall activity.
        2. Matplotlib — Rolling SMV mean for Fall vs Non-Fall
           simultaneously with SPC UCL, showing dynamic SMV
           differences across sequential records.
        """
        print("\n[ANIMATION] Generating animated visualizations...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            spc = self.stats.get('spc', {})

            # ── Animation 1: Plotly — SMV by Activity ────────
            frames = []
            for act in ALL_FOLDERS:
                arr = (
                    self.df_clean[
                        self.df_clean['ActivityType'] == act
                    ]['SMV'].dropna().tolist()
                )
                color = (
                    '#E63946' if act in FALL_FOLDERS
                    else '#457B9D'
                )
                frames.append(go.Frame(
                    data=[go.Histogram(
                        x=arr, nbinsx=60,
                        marker_color=color,
                        opacity=0.8,
                        name=act
                    )],
                    layout=go.Layout(
                        title_text=(
                            f'SMV Distribution — {act} '
                            f'({"Fall" if act in FALL_FOLDERS else "Non-Fall"})'
                        )
                    ),
                    name=act
                ))

            # Initial frame
            act0 = ALL_FOLDERS[0]
            arr0 = (
                self.df_clean[
                    self.df_clean['ActivityType'] == act0
                ]['SMV'].dropna().tolist()
            )
            smv_max = float(self.df_clean['SMV'].max()) * 1.05

            shapes = []
            if spc:
                shapes.append(dict(
                    type='line', x0=spc['UCL'], x1=spc['UCL'],
                    y0=0, y1=1, xref='x', yref='paper',
                    line=dict(color='red', dash='dash', width=2)
                ))

            fig = go.Figure(
                data=[go.Histogram(
                    x=arr0, nbinsx=60,
                    marker_color='#457B9D', opacity=0.8
                )],
                frames=frames,
                layout=go.Layout(
                    title=(
                        'SMV Distribution by Activity Type<br>'
                        '<sup>Red activities = Fall'
                        ' | Blue = Non-Fall'
                        ' | Red dashed = UCL</sup>'
                    ),
                    xaxis=dict(
                        title='SMV (g)', range=[0, smv_max]
                    ),
                    yaxis=dict(title='Frequency'),
                    shapes=shapes,
                    annotations=[dict(
                        x=spc.get('UCL', 0),
                        y=1.02, xref='x', yref='paper',
                        text=f"UCL ({spc.get('UCL',0):.2f}g)",
                        showarrow=False, font=dict(size=10)
                    )] if spc else [],
                    updatemenus=[dict(
                        type='buttons', showactive=True,
                        buttons=[
                            dict(
                                label='Play',
                                method='animate',
                                args=[None, dict(
                                    frame=dict(
                                        duration=1200,
                                        redraw=True
                                    ),
                                    fromcurrent=True
                                )]
                            ),
                            dict(
                                label='Pause',
                                method='animate',
                                args=[[None], dict(
                                    frame=dict(
                                        duration=0,
                                        redraw=False
                                    ),
                                    mode='immediate'
                                )]
                            )
                        ]
                    )],
                    sliders=[dict(
                        steps=[dict(
                            args=[[act], dict(
                                frame=dict(
                                    duration=1200, redraw=True
                                ),
                                mode='immediate'
                            )],
                            label=act,
                            method='animate'
                        ) for act in ALL_FOLDERS],
                        currentvalue=dict(
                            prefix='Activity: ', visible=True
                        )
                    )]
                )
            )
            fig.write_html('outputs/anim1_smv_by_activity.html')
            print("[ANIMATION] Saved: anim1_smv_by_activity.html")

            # ── Animation 2: Rolling SMV — Fall vs NonFall ────
            window = self.stats['rolling']['window']
            fl_arr = (
                self.df_fall['SMV'].dropna()
                .reset_index(drop=True)
            )
            nf_arr = (
                self.df_nonfal['SMV'].dropna()
                .reset_index(drop=True)
            )
            fl_roll = fl_arr.rolling(window).mean().dropna()
            nf_roll = nf_arr.rolling(window).mean().dropna()

            n_frames = min(100, min(len(fl_roll), len(nf_roll)))
            step_fl  = max(1, len(fl_roll) // n_frames)
            step_nf  = max(1, len(nf_roll) // n_frames)

            ucl_val = spc.get('UCL', None)
            mu_val  = spc.get('mean', None)

            y_max = max(fl_roll.max(), nf_roll.max()) * 1.1
            y_min = 0

            fig2, ax2 = plt.subplots(figsize=(12, 5))

            def update_roll(fi):
                ax2.clear()
                idx_fl = min(fi * step_fl + window,
                              len(fl_roll))
                idx_nf = min(fi * step_nf + window,
                              len(nf_roll))

                ax2.plot(
                    range(len(fl_roll[:idx_fl])),
                    fl_roll[:idx_fl].values,
                    color='#E63946', linewidth=1.2,
                    alpha=0.85, label='Fall rolling mean'
                )
                ax2.plot(
                    range(len(nf_roll[:idx_nf])),
                    nf_roll[:idx_nf].values,
                    color='#457B9D', linewidth=1.2,
                    alpha=0.85, label='Non-Fall rolling mean'
                )
                if ucl_val:
                    ax2.axhline(
                        ucl_val, color='darkred',
                        linestyle='--', linewidth=1.5,
                        label=f'UCL ({ucl_val:.2f} g)'
                    )
                if mu_val:
                    ax2.axhline(
                        mu_val, color='grey',
                        linestyle=':', linewidth=1,
                        label=f'Overall mean ({mu_val:.2f} g)'
                    )
                ax2.set_ylim(y_min, y_max)
                ax2.set_xlabel('Record Index', fontsize=10)
                ax2.set_ylabel('Rolling Mean SMV (g)',
                                fontsize=10)
                ax2.set_title(
                    f'Rolling Mean SMV (window={window}) —'
                    f' Fall vs Non-Fall\n'
                    f'Accelerometer Fall Detection Dataset'
                    f' | UCL Overlaid',
                    fontsize=11, fontweight='bold'
                )
                ax2.legend(fontsize=8, loc='upper right')
                ax2.grid(alpha=0.3)
                plt.tight_layout()

            ani2 = animation.FuncAnimation(
                fig2, update_roll,
                frames=n_frames,
                interval=80, repeat=False
            )
            ani2.save(
                'outputs/anim2_rolling_smv.gif',
                writer='pillow', fps=12
            )
            plt.close()
            print("[ANIMATION] Saved: anim2_rolling_smv.gif")

        except Exception as e:
            print(f"[ANIMATION] ERROR — {e}")
            raise

        print("[ANIMATION] All animations complete.")


# =============================================================
# PIPELINE EXECUTION
# =============================================================
if __name__ == '__main__':

    BASE_DIR = (
    "C:\Users\TUF\Downloads\BIO-04\BIO-04\fall-detection-accelerometer-data"    )

    pipeline = GaitFallPipeline(BASE_DIR)

    pipeline.ingest()
    pipeline.clean()
    pipeline.dataset_profile()
    pipeline.analyze()
    pipeline.visualize()
    pipeline.animate()

    print("\n[PIPELINE] All modules complete.")
    print("[PIPELINE] Outputs saved to outputs/ directory.")
    print("[PIPELINE] Data saved to data/ directory.")