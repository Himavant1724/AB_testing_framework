import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import beta
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest
import warnings
warnings.filterwarnings('ignore')

class ABTestingFramework:
    def __init__(self):
        self.alpha = 0.05  # Significance level
        self.power = 0.8   # Statistical power

    def generate_ab_test_data(self, n_control=1000, n_treatment=1000, 
                               control_rate=0.10, treatment_rate=0.12):
        """Generate synthetic A/B test data"""
        print("\n📊 Generating A/B test data...")

        np.random.seed(42)

        # Control group
        control_conversions = np.random.binomial(1, control_rate, n_control)
        control_revenue = np.where(
            control_conversions == 1,
            np.random.gamma(50, 2, n_control),
            0
        )

        # Treatment group
        treatment_conversions = np.random.binomial(1, treatment_rate, n_treatment)
        treatment_revenue = np.where(
            treatment_conversions == 1,
            np.random.gamma(55, 2, n_treatment),
            0
        )

        # Create dataframe
        control_df = pd.DataFrame({
            'group': 'control',
            'conversion': control_conversions,
            'revenue': control_revenue
        })

        treatment_df = pd.DataFrame({
            'group': 'treatment',
            'conversion': treatment_conversions,
            'revenue': treatment_revenue
        })

        df = pd.concat([control_df, treatment_df], ignore_index=True)

        print(f"✓ Control group: {n_control} users, {control_conversions.sum()} conversions ({control_rate:.1%} rate)")
        print(f"✓ Treatment group: {n_treatment} users, {treatment_conversions.sum()} conversions ({treatment_rate:.1%} rate)")

        return df

    def calculate_sample_size(self, baseline_rate, mde, alpha=0.05, power=0.8):
        """Calculate required sample size for A/B test"""
        print(f"\n📐 Calculating sample size...")
        print(f"  Baseline conversion rate: {baseline_rate:.1%}")
        print(f"  Minimum detectable effect (MDE): {mde:.1%}")
        print(f"  Significance level (α): {alpha}")
        print(f"  Statistical power: {power}")

        # Effect size (Cohen's h for proportions)
        p1 = baseline_rate
        p2 = baseline_rate + mde
        effect_size = 2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))

        # Calculate sample size
        analysis = TTestIndPower()
        sample_size = analysis.solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            ratio=1.0,
            alternative='two-sided'
        )

        print(f"\n✓ Required sample size per group: {int(np.ceil(sample_size))}")
        print(f"✓ Total sample size needed: {int(np.ceil(sample_size * 2))}")

        return int(np.ceil(sample_size))

    def frequentist_test(self, df):
        """Perform frequentist hypothesis test"""
        print("\n🎯 Running Frequentist A/B Test...")

        control = df[df['group'] == 'control']
        treatment = df[df['group'] == 'treatment']

        # Conversion rate test (proportions z-test)
        control_conversions = control['conversion'].sum()
        treatment_conversions = treatment['conversion'].sum()
        control_size = len(control)
        treatment_size = len(treatment)

        count = np.array([treatment_conversions, control_conversions])
        nobs = np.array([treatment_size, control_size])

        z_stat, p_value = proportions_ztest(count, nobs)

        control_rate = control_conversions / control_size
        treatment_rate = treatment_conversions / treatment_size
        lift = ((treatment_rate - control_rate) / control_rate) * 100

        print(f"\n{'='*60}")
        print("Conversion Rate Test Results")
        print(f"{'='*60}")
        print(f"Control conversion rate: {control_rate:.2%}")
        print(f"Treatment conversion rate: {treatment_rate:.2%}")
        print(f"Absolute difference: {(treatment_rate - control_rate):.2%}")
        print(f"Relative lift: {lift:.2f}%")
        print(f"Z-statistic: {z_stat:.4f}")
        print(f"P-value: {p_value:.4f}")

        if p_value < self.alpha:
            print(f"\n✓ SIGNIFICANT: Reject null hypothesis (p < {self.alpha})")
            print(f"  Treatment performs {'better' if treatment_rate > control_rate else 'worse'} than control")
        else:
            print(f"\n✗ NOT SIGNIFICANT: Fail to reject null hypothesis (p >= {self.alpha})")

        # Revenue test (t-test)
        control_revenue = control[control['conversion'] == 1]['revenue']
        treatment_revenue = treatment[treatment['conversion'] == 1]['revenue']

        if len(control_revenue) > 0 and len(treatment_revenue) > 0:
            t_stat, t_pvalue = stats.ttest_ind(treatment_revenue, control_revenue)

            print(f"\n{'='*60}")
            print("Revenue Per Conversion Test Results")
            print(f"{'='*60}")
            print(f"Control avg revenue: ${control_revenue.mean():.2f}")
            print(f"Treatment avg revenue: ${treatment_revenue.mean():.2f}")
            print(f"T-statistic: {t_stat:.4f}")
            print(f"P-value: {t_pvalue:.4f}")

            if t_pvalue < self.alpha:
                print(f"\n✓ SIGNIFICANT: Revenue difference is statistically significant")
            else:
                print(f"\n✗ NOT SIGNIFICANT: Revenue difference is not statistically significant")

        return {
            'control_rate': control_rate,
            'treatment_rate': treatment_rate,
            'lift': lift,
            'p_value': p_value,
            'is_significant': p_value < self.alpha
        }

    def bayesian_test(self, df, n_simulations=10000):
        """Perform Bayesian A/B test"""
        print(f"\n🎲 Running Bayesian A/B Test ({n_simulations:,} simulations)...")

        control = df[df['group'] == 'control']
        treatment = df[df['group'] == 'treatment']

        # Conversion data
        control_conversions = control['conversion'].sum()
        treatment_conversions = treatment['conversion'].sum()
        control_size = len(control)
        treatment_size = len(treatment)

        # Prior: Beta(1, 1) - uniform prior
        alpha_prior = 1
        beta_prior = 1

        # Posterior distributions
        alpha_control = alpha_prior + control_conversions
        beta_control = beta_prior + (control_size - control_conversions)

        alpha_treatment = alpha_prior + treatment_conversions
        beta_treatment = beta_prior + (treatment_size - treatment_conversions)

        # Sample from posteriors
        control_samples = np.random.beta(alpha_control, beta_control, n_simulations)
        treatment_samples = np.random.beta(alpha_treatment, beta_treatment, n_simulations)

        # Probability that treatment > control
        prob_treatment_better = (treatment_samples > control_samples).mean()

        # Expected loss
        expected_loss_treatment = np.maximum(control_samples - treatment_samples, 0).mean()
        expected_loss_control = np.maximum(treatment_samples - control_samples, 0).mean()

        print(f"\n{'='*60}")
        print("Bayesian Test Results")
        print(f"{'='*60}")
        print(f"Probability treatment > control: {prob_treatment_better:.2%}")
        print(f"Expected loss (choosing treatment): {expected_loss_treatment:.4f}")
        print(f"Expected loss (choosing control): {expected_loss_control:.4f}")

        # 95% credible intervals
        control_ci = np.percentile(control_samples, [2.5, 97.5])
        treatment_ci = np.percentile(treatment_samples, [2.5, 97.5])

        print(f"\nControl 95% credible interval: [{control_ci[0]:.4f}, {control_ci[1]:.4f}]")
        print(f"Treatment 95% credible interval: [{treatment_ci[0]:.4f}, {treatment_ci[1]:.4f}]")

        if prob_treatment_better > 0.95:
            print(f"\n✓ STRONG EVIDENCE: Treatment is better (>{95}% probability)")
        elif prob_treatment_better > 0.90:
            print(f"\n~ MODERATE EVIDENCE: Treatment likely better (>{90}% probability)")
        else:
            print(f"\n✗ WEAK EVIDENCE: Insufficient evidence for treatment superiority")

        return {
            'prob_treatment_better': prob_treatment_better,
            'control_samples': control_samples,
            'treatment_samples': treatment_samples,
            'expected_loss': expected_loss_treatment
        }

    def plot_results(self, df, bayesian_results):
        """Visualize A/B test results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Conversion rates
        conversion_summary = df.groupby('group')['conversion'].agg(['sum', 'count', 'mean'])
        axes[0, 0].bar(conversion_summary.index, conversion_summary['mean'], 
                       color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Conversion Rates by Group', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Conversion Rate')
        axes[0, 0].set_ylim(0, conversion_summary['mean'].max() * 1.2)
        for i, v in enumerate(conversion_summary['mean']):
            axes[0, 0].text(i, v + 0.005, f'{v:.2%}', ha='center', fontweight='bold')

        # Revenue distribution
        control_revenue = df[df['group'] == 'control']['revenue']
        treatment_revenue = df[df['group'] == 'treatment']['revenue']
        axes[0, 1].hist([control_revenue, treatment_revenue], bins=30, 
                        label=['Control', 'Treatment'], alpha=0.7, color=['#3498db', '#e74c3c'])
        axes[0, 1].set_title('Revenue Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Revenue')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()

        # Bayesian posterior distributions
        axes[1, 0].hist(bayesian_results['control_samples'], bins=50, alpha=0.6, 
                       label='Control', color='#3498db', density=True)
        axes[1, 0].hist(bayesian_results['treatment_samples'], bins=50, alpha=0.6,
                       label='Treatment', color='#e74c3c', density=True)
        axes[1, 0].set_title('Bayesian Posterior Distributions', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Conversion Rate')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].legend()

        # Probability of improvement
        lift_samples = ((bayesian_results['treatment_samples'] - bayesian_results['control_samples']) / 
                       bayesian_results['control_samples']) * 100
        axes[1, 1].hist(lift_samples, bins=50, color='#2ecc71', alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(0, color='red', linestyle='--', linewidth=2, label='No difference')
        axes[1, 1].set_title('Distribution of Relative Lift', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Relative Lift (%)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig('ab_test_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualizations saved")
        plt.show()

    def run_pipeline(self):
        """Execute A/B testing pipeline"""
        print("\n" + "="*60)
        print("A/B Testing Framework Pipeline")
        print("="*60)

        # Sample size calculation
        required_sample_size = self.calculate_sample_size(
            baseline_rate=0.10,
            mde=0.02,  # 2% absolute increase
            alpha=0.05,
            power=0.8
        )

        # Generate test data
        df = self.generate_ab_test_data(
            n_control=1000,
            n_treatment=1000,
            control_rate=0.10,
            treatment_rate=0.12
        )

        # Frequentist test
        freq_results = self.frequentist_test(df)

        # Bayesian test
        bayes_results = self.bayesian_test(df, n_simulations=10000)

        # Visualizations
        print("\n📈 Generating visualizations...")
        self.plot_results(df, bayes_results)

        # Save results
        df.to_csv('ab_test_data.csv', index=False)
        print("\n✓ Test data saved to 'ab_test_data.csv'")

        summary_df = pd.DataFrame({
            'Metric': ['Control Rate', 'Treatment Rate', 'Lift', 'Frequentist P-value', 
                      'Bayesian Prob(Treatment > Control)'],
            'Value': [
                f"{freq_results['control_rate']:.2%}",
                f"{freq_results['treatment_rate']:.2%}",
                f"{freq_results['lift']:.2f}%",
                f"{freq_results['p_value']:.4f}",
                f"{bayes_results['prob_treatment_better']:.2%}"
            ]
        })
        summary_df.to_csv('ab_test_summary.csv', index=False)
        print("✓ Summary saved to 'ab_test_summary.csv'")

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    framework = ABTestingFramework()
    framework.run_pipeline()
