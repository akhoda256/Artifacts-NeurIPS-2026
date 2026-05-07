import math

import numpy as np
import pickle
from matplotlib import pyplot as plt
from scipy.stats import weibull_min, exponweib


class LaDvfs:
    def __init__(self, _core_freq_nominal = 0.9e9, _mem_freq_nominal = 5e9, _core_voltage_nominal = 1.1, _c = 2e-9, _gamma = 500e-3):
        self.core_freq_nominal = _core_freq_nominal
        self.mem_freq_nominal = _mem_freq_nominal
        self.core_voltage_nominal = _core_voltage_nominal
        self.mem_to_core_freq_ratio = self.mem_freq_nominal / self.core_freq_nominal
        self.c = _c
        self.gamma = _gamma
        self.xi = self.gamma * self.mem_to_core_freq_ratio

    def calc_energy_for_optimal_offline_execution(self, jobs):
        res = []
        for job in jobs:
            sf = job["execution_time"] / job["wcet"]
            tf = job["execution_time"] / sf
            vdd_f = sf * self.core_voltage_nominal
            f_clk = sf * self.core_freq_nominal
            e_mem =  self.xi * self.core_freq_nominal * tf / 1000
            e_core = self.c * vdd_f * vdd_f * f_clk * tf / 1000
            res += [(e_mem, e_core)]
        return res

    def calc_energy_for_no_dvfs_execution(self, jobs):
        res = []
        for job in jobs:
            e_mem = self.xi * self.core_freq_nominal * job["execution_time"]/1000
            e_core = self.c * self.core_voltage_nominal * self.core_voltage_nominal * self.core_freq_nominal * job["execution_time"] / 1000
            res += [(e_mem, e_core)]
        return res

    def execute_simulation(self):
        np.random.seed(10)

        self.avg_ratio_display = {
            "md-known": [np.float64(1.0), np.float64(6.426350052405737), np.float64(8.861292379697787), np.float64(
                    10.6714182410549), np.float64(11.921046853965505), np.float64(12.790336034361465),
                   np.float64(14.035300158723963), np.float64(
                    15.446743454678584)],
            "aes-known": [np.float64(1.0), np.float64(4.532178766576445), np.float64(6.444560257574923), np.float64(
                    7.416208309633706), np.float64(8.200549884808776)],
            "sha-known": [np.float64(1.0), np.float64(5.1849553494003295), np.float64(7.44130170382923),
                    np.float64(8.78793181280139), np.float64(9.569697644318722),
                    np.float64(10.722052570235547)],
            "djpeg-known": [np.float64(1.0), np.float64(4.498720972315586),
                      np.float64(6.404820492149165), np.float64(7.370701264693544),
                      np.float64(8.123447319361674)],
            "h264-known":
                [np.float64(1.0), np.float64(1.2133262447581714), np.float64(1.4444835507023748),
                 np.float64(1.652487116464297), np.float64(1.770610926353059),
                  np.float64(1.8901553825118427)],
            "h264-unknown": [np.float64(1.6082639992404548), np.float64(1.6886980574843287), np.float64(1.7505105694494911),
                   np.float64(1.8010888180812088), np.float64(1.8408243841228948), np.float64(1.8901600843465531)],
            "md-unknown": [np.float64(3.70268378611496), np.float64(8.511869273668283), np.float64(10.048289886720077),
                 np.float64(11.186847153668191), np.float64(12.14847372666673),
                 np.float64(13.53681255015457), np.float64(14.570508420943648),
                 np.float64(15.378983130282005)],
            "djpeg-unknown": [np.float64(3.201135204772368), np.float64(5.703208738097227), np.float64(6.716949458758448),
                    np.float64(7.42121113482356), np.float64(7.824612790318844), np.float64(8.060022922248455)],
            "sha-unknown": [np.float64(3.450577799129419), np.float64(6.827501163356274), np.float64(8.04023077401041),
                  np.float64(9.00603060578384), np.float64(9.68237356780741),
                  np.float64(10.759850397837111)],
            "md-cjpeg-djpeg-known": [np.float64(1.0), np.float64(5.6290188097786364), np.float64(7.851499928710648),
                                 np.float64(9.305478772575599), np.float64(10.245278878464232),
                                 np.float64(10.85449055793007),
                                 np.float64(11.564901013987123),
                                 np.float64(12.285319051109694)],
            "md-aes-sha-known": [np.float64(1.0), np.float64(5.4091447564661195), np.float64(7.5912546553106806),
                             np.float64(8.952355039603937), np.float64(9.815038228979361),
                             np.float64(10.335310679053261),
                             np.float64(10.9256574787251), np.float64(11.452564031892406)],
            "aes-cjpeg-stencil-known": [np.float64(1.0), np.float64(5.199108543212397), np.float64(7.355966685835946),
                                    np.float64(8.669921842359496), np.float64(9.459620387135592),
                                    np.float64(9.932259382591377),
                                    np.float64(10.70672450045562)],
            "stencil-sha-h264-known": [np.float64(1.0), np.float64(4.075497081280697), np.float64(5.547707286502652),
                                   np.float64(6.451423749662816), np.float64(6.983577450676123),
                                   np.float64(7.304662975653991),
                                   np.float64(7.720123750303705)],
            "djpeg-h264-stencil-known": [np.float64(1.0), np.float64(3.8424606238449117), np.float64(5.206310780882155),
                                     np.float64(5.953233144474584),
                                        np.float64(6.373704140887579),
                                     np.float64(6.814331008525682)],
            "md-cjpeg-djpeg-unknown": [np.float64(3.5066665523471614), np.float64(7.354029255125391),
                                 np.float64(8.642939504253345), np.float64(9.622967172695283),
                                 np.float64(10.378221829950993), np.float64(10.917150972161895),
                                np.float64(11.582634993616539),
                                 np.float64(12.285319051109694)],
            "md-aes-sha-unknown": [np.float64(3.4550280794774246), np.float64(7.03927676024944),
                             np.float64(8.270448596163215), np.float64(9.233550466566689),
                             np.float64(9.907752213732387), np.float64(10.376922316391733),
                            np.float64(10.909227128926673),
                             np.float64(11.429113513950174)],
            "aes-cjpeg-stencil-unknown": [np.float64(3.419327698935009), np.float64(6.756859887985315),
                                    np.float64(7.962238208040102), np.float64(8.880245388039556),
                                    np.float64(9.522654165059217),
                                    np.float64(10.220702145606403), np.float64(10.668695038133025)],
            "stencil-sha-h264-unknown": [np.float64(2.831810130170385), np.float64(5.145982245165259),
                                   np.float64(5.964201317379151), np.float64(6.59096806061874),
                                np.float64(7.309848744329509),
                                np.float64(7.719304037033218)],
            "djpeg-h264-stencil-unknown": [np.float64(2.7484599002965697), np.float64(4.772556011750645),
                                     np.float64(5.524554688443534), np.float64(6.064881954347207),
                                     np.float64(6.40450165875649), np.float64(6.812513097522114)],
            "md-cjpeg-djpeg-known-sb": [np.float64(1.0), np.float64(5.6290188097786364), np.float64(7.851499928710648),
                                     np.float64(9.305478772575599), np.float64(10.245278878464232),
                                     np.float64(10.85449055793007),
                                     np.float64(11.564901013987123),
                                     np.float64(12.815120523733869),
                                     np.float64(13.491185477183452), np.float64(13.49032157611877)],

            "md-cjpeg-djpeg-unknown-sb": [np.float64(2.3149105532144287), np.float64(3.5066665523471614), np.float64(4.861000343339416), np.float64(7.977852894316679),
                                 np.float64(9.379519721892672), np.float64(10.42003530960238),
                                 np.float64(11.17663480952935),
                                 np.float64(12.078028494999964),
                                 np.float64(12.975007973086662)]
        }
        self.comp_ratio_display = {
            "md-cjpeg-djpeg-unknown-sb":
                [
                    3.617454825067281,
                    13.674813598094257, 105.53272966347407, 135.82372958955312, 163.89198381818645,
                 189.6313750209914, 213.13464619534597, 254.1424463904129, 288.42789284540123, 317.35031631810403,
                 341.99569345389864, 376.35999999999996],
            "md-cjpeg-djpeg-known-sb": [1.0, 99.8161694520967, 135.82372958955312, 163.89198381818645, 189.6313750209914, 213.13464619534597,
             254.1424463904129, 288.42789284540123, 317.35031631810403, 341.99569345389864, 376.35999999999996]
        }


        apps2 = {
            # "h264": (11.46, 7.56, 6.50),
            # "cjpeg": (13.90, 5.22, 0.88),
            # "djpeg": (14.79, 3.78, 1.82),
            # "md": (15.52, 7.11, 0.80),
            # "stencil": (15.97, 5.92, 1.41),
            # "aes": (16.19, 4.62, 1.94),
            "sha": (12.94, 4.1, 1.11)
        }
        apps = {
            "h264": ((11.46, 7.56, 6.50), np.round(np.linspace(1, 1.76, 8), 2)),
            "md": ((15.52, 7.11, 0.80), [x for x in range(1,9)] + [y for y in range(10, 18,2)] + [19.40]),
            #"aes": ((16.19, 4.62, 1.94), [x for x in range(1, 9)] + [8.33]),
            "djpeg": ((14.79, 3.78, 1.82), [x for x in range(1, 9)] + [8.13]),
            "sha": ((12.94, 4.1, 1.11),[x for x in range(1, 12)] + [11.63])
        }

        apps1 = {
            "h264": (11.46, 7.56, 6.50),
            "cjpeg": (13.90, 5.22, 0.88),
            "djpeg": (14.79, 3.78, 1.82),
            "md": (15.52, 7.11, 0.80),
            "stencil": (15.97, 5.92, 1.41),
            "aes": (16.19, 4.62, 1.94),
            "sha": (12.94, 4.1, 1.11)
        }

        benchmarks1 = [
            (["md", "cjpeg", "djpeg"], [x for x in range(1,9)] + [y for y in range(10, 18,2)] + [19.40]),
            (["md", "aes", "sha"], [x for x in range(1,9)] + [y for y in range(10, 18,2)] + [19.40]),
            (["aes", "cjpeg", "stencil"], [x for x in range(1,9)] + [y for y in range(10, 16,2)] + [15.87]),
            (["stencil", "sha", "h264"], [x for x in range(1, 12)] + [11.63]),
            (["djpeg", "h264", "stencil"], [x for x in range(1, 12)] + [11.36]),
        ]

        #self.test_overhead_bound(apps2, True)
        #self.test_overhead_bound(apps2, False)
        #self.test_robustness_bound(apps2, True)
        #self.test_robustness_bound(apps2, False)
        #self.test_consistency_bound(apps2, False)
        #self.test_consistency_bound(apps2, True)
        #self.single_app_data_gathering(apps, True)
        #self.analyze_draw_figure(apps, True)
        #self.single_app_data_gathering(apps, False)
        #self.analyze_draw_figure(apps, False)
        #self.multiple_apps_data_gathering(benchmarks1, apps1, True)
        #self.analyze_multiple_app_draw_figure(benchmarks1, apps1, True)
        #self.multiple_apps_data_gathering(benchmarks1, apps1, False)
        self.analyze_multiple_app_draw_figure(benchmarks1[1:], apps1, False)
        #self.multiple_speed_data_gathering(benchmarks1[0], apps1, True)
        #self.analyze_multi_speed_app_draw_figure(benchmarks1[0], apps1, True)
        #self.multiple_speed_data_gathering(benchmarks1[0], apps1, False)
        #self.analyze_multi_speed_app_draw_figure(benchmarks1[0], apps1, False)

    def test_overhead_bound(self, apps, is_error_bound_known=False):
        n_instance = 1
        opt_improvements = []
        for app in apps:
            dvp_comp_ratio = {}
            for eta_pow in range(0, 6):
                dvp_comp_ratio[eta_pow] = []
            for iter in range(n_instance):
                (wcet, acet, bcet) = apps[app]
                rho = self.calc_rho(bcet, wcet)
                jobs = self.generate_job(bcet, acet, wcet, 80000)
                for job in jobs:
                    print(job)
                    opt = self.calc_energy_for_optimal_offline_execution([job])[0]
                    print("opt = ", opt)
                    no_dvfs = self.calc_energy_for_no_dvfs_execution([job])[0]
                    print("no_dvfs = ", no_dvfs)
                    opt_imp = no_dvfs[1] / opt[1]
                    print("opt_imp =", opt_imp)
                    opt_improvements.append(opt_imp)
                    for eta_pow in range(0, 6):
                        if rho < pow(2, eta_pow-1):
                            break
                        if is_error_bound_known:
                            dvp = self.calc_energy_for_dvp_execution_known_error([job], min(rho, pow(2, eta_pow)))[0]
                        else:
                            dvp = self.calc_energy_for_dvp_execution_unknown_error([job], min(rho, pow(2, eta_pow)))[0]
                        print("dvp = ", dvp)
                        dvp_comp = dvp[1] / no_dvfs[1]
                        print("dvp_comp = ", dvp_comp, "eta_pow = ", eta_pow)
                        dvp_comp_ratio[eta_pow].append(dvp_comp)

                    # eta = pow(2, 0)
                    # alg = calc_bound(job, eta, 1.5)
                    # after collecting all improvements, plot the histogram
                # Find the maximum y value across all histograms
                global_max = 0
                for eta_pow in range(0, 6):
                    if rho < pow(2, eta_pow - 1):
                        break
                    counts, _ = np.histogram(dvp_comp_ratio[eta_pow], bins=40)
                    max_count = max(counts)
                    if max_count > global_max:
                        global_max = max_count
                plt.figure()
                plt.hist(opt_improvements, bins=40)
                plt.xlabel("No DVFS / Optimal Energy")
                plt.ylabel("Frequency")
                plt.title("Histogram of Energy Improvement Ratios (opt_imp)")
                plt.show()
                # First, determine global min and max across all data
                all_ratios = [val for sublist in dvp_comp_ratio.values() for val in sublist]
                x_min = min(all_ratios)
                x_max = max(all_ratios)
                for eta_pow in range(0, 6):
                    if rho < pow(2, eta_pow - 1):
                        break
                    overhead_ratio = self.calc_overhead_ratio(eta=pow(2, eta_pow), rho=rho)
                    max_val = max(dvp_comp_ratio[eta_pow])
                    print(f"overhead_ratio = {overhead_ratio}, x_max = {max_val}")
                    error_bound_assumption = "known" if is_error_bound_known else "unknown"
                    file_addr = "result/overhead_ratio_plot-" + app + "-" + str(min(rho, pow(2, eta_pow))) + "-" + error_bound_assumption + ".png"
                    self.draw_histogram(app, dvp_comp_ratio, eta_pow, global_max, rho, x_max, x_min,
                                        "LA-DVFS / No-DVFS Core Energy",
                                        "Histogram of Core Energy Overhead Ratios (eta = " + str(min(rho, pow(2, eta_pow))) +")",
                                        overhead_ratio, file_addr)


    def calc_rho(self, bcet, wcet):
        rho = 0
        if rho < wcet / bcet:
            rho = wcet / bcet
        rho = round(rho, 2)
        return rho

    def generate_jobs_gpu(self, bcet_ms, avg_ms, wcet_ms, num_jobs=1000, a=1.5, c=1.5, wcet_quantile=0.999, seed=None):
        if seed is not None:
            np.random.seed(seed)

        # Get quantile-based raw distribution range
        raw_min = exponweib.ppf(0.001, a, c)
        raw_max = exponweib.ppf(wcet_quantile, a, c)

        # Linearly map raw range to [bcet_ms, wcet_ms]
        scale = (wcet_ms - bcet_ms) / (raw_max - raw_min)
        loc = bcet_ms - raw_min * scale

        # Generate samples and clip
        samples_ms = exponweib.rvs(a, c, loc=loc, scale=scale, size=num_jobs)
        samples_ms = np.clip(samples_ms, bcet_ms, wcet_ms)

        return samples_ms.tolist()

    def generate_job(self, bcet, acet, wcet, nJob):
        result = []
        exec_times = self.generate_jobs_gpu(bcet, acet, wcet, nJob)
        for i in range(nJob):
            exec_time = exec_times[i]
            result.append({
                "job_id": i,
                "bcet": bcet,
                "acet": acet,
                "wcet": wcet,
                "execution_time": round(exec_time, 2)
            })
        return result

    def draw_histogram(self, app, dvp_comp_ratio, eta_pow, global_max, rho, x_max, x_min, x_title, title, overhead_ratio, file_addr):
        plt.figure()
        plt.hist(dvp_comp_ratio[eta_pow], bins=40)

        plt.axvline(x=overhead_ratio, color='red', linestyle='--', linewidth=2, label='x = ' + str(overhead_ratio))
        plt.xlabel(x_title)
        plt.ylabel("Count")
        plt.title(title)
        plt.ylim(0, global_max + 1)  # Add 1 for padding
        plt.xlim(x_min, x_max * 1.1)  # ✅ Set consistent x-axis range
        plt.savefig(file_addr, bbox_inches='tight')
        plt.show()

    def calc_overhead_ratio(self, s_B=1.5, eta=1, rho=1):
        s_B_square = s_B * s_B
        if eta <= rho:
            return s_B_square + ((s_B_square/pow(eta*s_B - eta + 1, 2)) - s_B_square) * (1.0/eta)
        else:
            return s_B_square + ((s_B_square / pow(rho*s_B - rho + 1, 2)) - s_B_square) * (1.0 / rho)

    def calc_energy_for_dvp_execution_unknown_error(self, jobs, eta_max, s_B=1.5):
        res = []
        for job in jobs:
            e_hat = self.predict_with_uniform_error(eta_max, job)
            print(f"[DEBUG] Ehat: {e_hat}, E: {job['execution_time']}")
            if e_hat >= job["execution_time"]:
                res += [self.calc_dvp_saving_phase_energy_unknown_error(job, s_B, e_hat, job["execution_time"])]
            else:
                e_leak_phase1, e_dyn_phase1 = self.calc_dvp_saving_phase_energy_unknown_error(job, s_B, e_hat, t_exec = e_hat)
                e_leak_phase2 ,e_dyn_phase2 =  self.calc_dvp_boost_energy(job, s_B=s_B, e_hat=e_hat)
                e_leak = e_leak_phase1 + e_leak_phase2
                e_dyn = e_dyn_phase1 + e_dyn_phase2
                res += [(e_leak, e_dyn)]
        return res

    def predict_with_uniform_error(self, eta, job):
        min_val = job["execution_time"] / eta
        max_val = job["execution_time"] * eta
        rand_val = np.random.uniform(low=max(job["bcet"], min_val), high=min(max_val, job["wcet"]), size=1)[0]
        # print(f"[DEBUG] Range: ({min_val}, {max_val}), Sample: {rand_val}")
        return round(rand_val, 2)

    def calc_dvp_saving_phase_energy_unknown_error(self, job, s_B, e_hat, t_exec):
        lambda_i = 1 - (1 / s_B) * (1 - (e_hat / job["wcet"]))
        return self.calc_dvp_saving_phase_energy(e_hat, job, lambda_i, t_exec)

    def calc_dvp_saving_phase_energy(self, e_hat, job, lambda_i, t_exec):
        sf_hat = e_hat / (lambda_i * job["wcet"])
        vdd_f_hat = sf_hat * self.core_voltage_nominal
        f_clk_hat = sf_hat * self.core_freq_nominal
        tf_hat = t_exec / sf_hat
        e_leak_phase1 = self.xi * vdd_f_hat * tf_hat / 1000
        e_dyn_phase1 = self.c * vdd_f_hat * vdd_f_hat * f_clk_hat * tf_hat / 1000
        return e_leak_phase1, e_dyn_phase1

    def calc_dvp_boost_energy(self, job, s_B, e_hat):
        vdd_f_boost = s_B * self.core_voltage_nominal
        f_clk_boost = s_B * self.core_freq_nominal
        tf_boost = (job["execution_time"] - e_hat) / s_B
        e_leak_phase2 = self.xi * vdd_f_boost * tf_boost / 1000
        e_dyn_phase2 = self.c * vdd_f_boost * vdd_f_boost * f_clk_boost * tf_boost / 1000
        return e_leak_phase2, e_dyn_phase2

    def calc_energy_for_dvp_execution_known_error(self, jobs, eta_max, s_B=1.5):
        res = []
        for job in jobs:
            e_hat = self.predict_with_uniform_error(eta_max, job)
            print(f"[DEBUG] Ehat: {e_hat}, E: {job['execution_time']}")
            if e_hat >= job["execution_time"]:
                res += [self.calc_dvp_saving_phase_energy_known_error(job, eta_max, s_B, e_hat, t_exec = job["execution_time"])]
            else:
                e_leak_phase1, e_dyn_phase1 = self.calc_dvp_saving_phase_energy_known_error(job, eta_max, s_B, e_hat, t_exec = e_hat)
                e_leak_phase2 ,e_dyn_phase2 =  self.calc_dvp_boost_energy(job, s_B=s_B, e_hat=e_hat)
                e_leak = e_leak_phase1 + e_leak_phase2
                e_dyn = e_dyn_phase1 + e_dyn_phase2
                res += [(e_leak, e_dyn)]
        return res

    def calc_energy_for_dvp_execution_known_error_consistency(self, jobs, eta_max, s_B=1.5):
        res = []
        for job in jobs:
            e_hat = self.predict_with_uniform_error(1, job)
            print(f"[DEBUG] Ehat: {e_hat}, E: {job['execution_time']}")
            if e_hat >= job["execution_time"]:
                res += [self.calc_dvp_saving_phase_energy_known_error(job, eta_max, s_B, e_hat, t_exec = job["execution_time"])]
            else:
                e_leak_phase1, e_dyn_phase1 = self.calc_dvp_saving_phase_energy_known_error(job, eta_max, s_B, e_hat, t_exec = e_hat)
                e_leak_phase2 ,e_dyn_phase2 =  self.calc_dvp_boost_energy(job, s_B=s_B, e_hat=e_hat)
                e_leak = e_leak_phase1 + e_leak_phase2
                e_dyn = e_dyn_phase1 + e_dyn_phase2
                res += [(e_leak, e_dyn)]
        return res

    def calc_dvp_saving_phase_energy_known_error(self, job, eta_max, s_B, e_hat, t_exec):
        lambda_i = 1 - (1 / s_B) * ((min(eta_max * e_hat, job["wcet"]) / job["wcet"]) - (e_hat / job["wcet"]))
        return self.calc_dvp_saving_phase_energy(e_hat, job, lambda_i, t_exec)


    def test_robustness_bound(self, apps, is_error_bound_known=False):
        n_instance = 1
        opt_improvements = []
        for app in apps:
            dvp_comp_ratio = {}
            for eta_pow in range(0, 6):
                dvp_comp_ratio[eta_pow] = []
            for iter in range(n_instance):
                (wcet, acet, bcet) = apps[app]
                rho = self.calc_rho(bcet, wcet)
                jobs = self.generate_job(bcet, acet, wcet, 80000)
                for job in jobs:
                    print(job)
                    opt = self.calc_energy_for_optimal_offline_execution([job])[0]
                    print("opt = ", opt)
                    no_dvfs = self.calc_energy_for_no_dvfs_execution([job])[0]
                    print("no_dvfs = ", no_dvfs)
                    opt_imp = no_dvfs[1] / opt[1]
                    print("opt_imp =", opt_imp)
                    opt_improvements.append(opt_imp)
                    for eta_pow in range(0, 6):
                        if rho < pow(2, eta_pow-1):
                            break
                        if is_error_bound_known:
                            dvp = self.calc_energy_for_dvp_execution_known_error([job], min(rho, pow(2, eta_pow)))[0]
                        else:
                            dvp = self.calc_energy_for_dvp_execution_unknown_error([job], min(rho, pow(2, eta_pow)))[0]
                        print("dvp = ", dvp)
                        dvp_comp = dvp[1] / opt[1]
                        print("dvp_comp = ", dvp_comp, "eta_pow = ", eta_pow)
                        dvp_comp_ratio[eta_pow].append(dvp_comp)

                    # eta = pow(2, 0)
                    # alg = calc_bound(job, eta, 1.5)
                    # after collecting all improvements, plot the histogram
                # Find the maximum y value across all histograms
                global_max = 0
                for eta_pow in range(1, 6):
                    if rho < pow(2, eta_pow - 1):
                        break
                    counts, _ = np.histogram(dvp_comp_ratio[eta_pow], bins=40)
                    max_count = max(counts)
                    if max_count > global_max:
                        global_max = max_count
                plt.figure()
                plt.hist(opt_improvements, bins=40)
                plt.xlabel("No DVFS / Optimal Energy")
                plt.ylabel("Frequency")
                plt.title("Histogram of Energy Improvement Ratios (opt_imp)")
                plt.show()
                # First, determine global min and max across all data
                all_ratios = [val for sublist in dvp_comp_ratio.values() for val in sublist]
                x_min = min(all_ratios)
                x_max = max(all_ratios)
                for eta_pow in range(0, 6):
                    if rho < pow(2, eta_pow - 1):
                        break
                    max_val = max(dvp_comp_ratio[eta_pow])
                    print("maxVal = ", max_val)
                    overhead_ratio = self.calc_robustness_bound(eta=pow(2, eta_pow), rho=rho, is_error_known=is_error_bound_known)
                    print(f"robustness_bound = {overhead_ratio} and maximum value detected in exprement = {max_val}")
                    if max_val > overhead_ratio:
                        print("robustness bound is incorrect!!!!")
                    error_bound_assumption = "known" if is_error_bound_known else "unknown"
                    file_addr = "result/robustness_bound_plot-" + app + "-" + str(min(rho, pow(2, eta_pow)))  + "-" + error_bound_assumption + ".png"
                    self.draw_histogram(app, dvp_comp_ratio, eta_pow, global_max, rho, x_max, x_min,
                                        "DVP / OPT Core Energy",
                                        "Histogram of Core Energy Robustness Bound (eta = " + str(min(rho, pow(2, eta_pow))) +")",
                                        overhead_ratio, file_addr)

    def calc_robustness_bound_underprediction_first_term(self, s_B=1.5, eta=1, rho=1, is_error_known=True):
        if eta <= rho and is_error_known:
            return 1.0 / pow(1 - (1.0/s_B)*(1-(1.0/eta)), 2)
        else:
            return 1.0 / pow(1 - (1.0/s_B)*(1-(eta/rho)), 2)

    def calc_robustness_bound_underprediction_second_term(self, s_B=1.5, eta=1, rho=1, is_error_known=True):
        s_B_squared = s_B * s_B
        rho_squared = rho * rho
        if rho < 3.0/2.0:
            if eta <= rho:
                return ((eta - 1) / pow(eta, 3)) * s_B_squared * rho_squared
            else:
                return ((rho - 1) / pow(rho, 3)) * s_B_squared
        else:
            if eta <= rho:
                if eta < 3.0/2.0:
                    return ((eta - 1) / pow(eta, 3)) * s_B_squared * rho_squared
                else:
                    return (4.0/27.0)*s_B_squared * rho_squared
            else:
                return (4.0/27.0)*s_B_squared * rho_squared

    def calc_robustness_bound_underprediction(self, s_B=1.5, eta=1, rho=1, is_error_known=True):
        term1 = self.calc_robustness_bound_underprediction_first_term(s_B, eta, rho, is_error_known)
        term2 = self.calc_robustness_bound_underprediction_second_term(s_B, eta, rho, is_error_known)
        return term1 + term2

    def calc_robustness_bound_overprediciton(self, s_B=1.5, eta=1.0, rho=1.0, is_error_known=True):
        if eta < rho:
            if is_error_known:
                return max(pow(eta,2) / pow(1 - (1.0/s_B)*(1-(eta/min(eta*eta, rho))) , 2), pow(min(eta, rho/eta), 2)/pow(1 - (1.0/s_B)*(1-(1/eta)) , 2))
            else:
                return pow(eta, 2) / pow(1 - (1.0/s_B)*(1-(eta/rho)), 2)
        else:
            return pow(rho, 2)

    def calc_robustness_bound(self, s_B=1.5, eta=1, rho=1, is_error_known=True):
        overprediciton_bound = self.calc_robustness_bound_overprediciton(s_B, eta, rho, is_error_known)
        underprediction_bound = self.calc_robustness_bound_underprediction(s_B, eta, rho, is_error_known)
        return max(overprediciton_bound, underprediction_bound)


    def test_consistency_bound(self, apps, is_error_bound_known=False):
        n_instance = 1
        opt_improvements = []
        eta_iter = 1
        if is_error_bound_known:
            eta_iter = 6
        for app in apps:
            dvp_comp_ratio = {}
            for eta_pow in range(0, eta_iter):
                dvp_comp_ratio[eta_pow] = []
            for iter in range(n_instance):
                (wcet, acet, bcet) = apps[app]
                rho = self.calc_rho(bcet, wcet)
                jobs = self.generate_job(bcet, acet, wcet, 80000)
                for job in jobs:
                    print(job)
                    opt = self.calc_energy_for_optimal_offline_execution([job])[0]
                    print("opt = ", opt)
                    no_dvfs = self.calc_energy_for_no_dvfs_execution([job])[0]
                    print("no_dvfs = ", no_dvfs)
                    opt_imp = no_dvfs[1] / opt[1]
                    print("opt_imp =", opt_imp)
                    opt_improvements.append(opt_imp)
                    for eta_pow in range(0, eta_iter):
                        if rho < pow(2, eta_pow-1):
                            break
                        if is_error_bound_known:
                            dvp = self.calc_energy_for_dvp_execution_known_error_consistency([job], min(rho, pow(2, eta_pow)))[0]
                        else:
                            dvp = self.calc_energy_for_dvp_execution_unknown_error([job], min(rho, pow(2, eta_pow)))[0]
                        print("dvp = ", dvp)
                        dvp_comp = dvp[1] / opt[1]
                        print("dvp_comp = ", dvp_comp, "eta_pow = ", eta_pow)
                        dvp_comp_ratio[eta_pow].append(dvp_comp)

                    # eta = pow(2, 0)
                    # alg = calc_bound(job, eta, 1.5)
                    # after collecting all improvements, plot the histogram
                # Find the maximum y value across all histograms
                global_max = 0
                for eta_pow in range(1, 1):
                    if rho < pow(2, eta_pow - 1):
                        break
                    counts, _ = np.histogram(dvp_comp_ratio[eta_pow], bins=40)
                    max_count = max(counts)
                    if max_count > global_max:
                        global_max = max_count
                plt.figure()
                plt.hist(opt_improvements, bins=40)
                plt.xlabel("No DVFS / Optimal Energy")
                plt.ylabel("Frequency")
                plt.title("Histogram of Energy Improvement Ratios (opt_imp)")
                plt.show()
                # First, determine global min and max across all data
                all_ratios = [val for sublist in dvp_comp_ratio.values() for val in sublist]
                x_min = min(all_ratios)
                x_max = max(all_ratios)
                for eta_pow in range(0, eta_iter):
                    if rho < pow(2, eta_pow - 1):
                        break
                    max_val = max(dvp_comp_ratio[eta_pow])
                    print("maxVal = ", max_val)
                    overhead_ratio = self.calc_consistency_bound(rho=rho, eta=pow(2, eta_pow), is_error_bound_known=is_error_bound_known)
                    print(f"consistency_bound = {overhead_ratio} and maximum value detected in exprement = {max_val}")
                    if max_val > overhead_ratio:
                        print("robustness bound is incorrect!!!!")
                    error_bound_assumption = "known" if is_error_bound_known else "unknown"
                    file_addr = "result/consistency_bound_plot-" + app + "-" + str(min(rho, pow(2, eta_pow))) + "-" + error_bound_assumption + ".png"
                    self.draw_histogram_without_size_bound(app, dvp_comp_ratio, eta_pow, global_max, rho, x_max, x_min,
                                        "LA-DVFS / OPT Core Energy",
                                        "Histogram of Core Energy Robustness Bound (eta = " + str(min(rho, pow(2, eta_pow))) +")",
                                        overhead_ratio, file_addr)

    def calc_consistency_bound(self, s_B=1.5, rho=1.0, eta=1.0, is_error_bound_known=False):
        if is_error_bound_known:
            if eta < rho:
                return 1.0 / pow((1 - (1.0 / s_B) * (1.0 - (1.0 / eta))), 2)
            else:
                return 1.0 / pow((1 - (1.0 / s_B) * (1.0 - (1.0 / rho))), 2)
        else:
            return 1.0 / pow((1-(1.0/s_B)*(1.0-(1.0/rho))),2)

    def draw_histogram_without_size_bound(self, app, dvp_comp_ratio, eta_pow, global_max, rho, x_max, x_min, x_title, title, overhead_ratio, file_addr):
        plt.figure()
        plt.hist(dvp_comp_ratio[eta_pow], bins=40)

        plt.axvline(x=overhead_ratio, color='red', linestyle='--', linewidth=2, label='x = ' + str(overhead_ratio))
        plt.xlabel(x_title)
        plt.ylabel("Count")
        plt.title(title)
        plt.savefig(file_addr, bbox_inches='tight')
        plt.show()

    def single_app_data_gathering(self, apps, is_error_known: True):
        for app in apps:
            dvp_comp_ratio_map = {}

            (wcet, acet, bcet) = apps[app][0]
            eta_arr = apps[app][1]
            rho = self.calc_rho(bcet, wcet)

            jobs = self.generate_job(bcet, acet, wcet, 100000)
            energy_opt = self.calc_energy_for_optimal_offline_execution(jobs)
            energy_no_dvfs = self.calc_energy_for_no_dvfs_execution(jobs)

            for eta in eta_arr:
                if is_error_known:
                    energy_dvp = self.calc_energy_for_dvp_execution_known_error(jobs, min(eta, rho))
                else:
                    energy_dvp = self.calc_energy_for_dvp_execution_unknown_error(jobs, min(eta, rho))

                dvp_comp_ratio_map[eta] = [dvp[1] / opt[1] for dvp, opt in zip(energy_dvp, energy_opt)]
            no_dvfs_comp_ratio = [no_dvfs[1] / opt[1] for no_dvfs, opt in zip(energy_no_dvfs, energy_opt)]
            self.save_outputs_to_file(app, dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio, is_error_known)

    def save_outputs_to_file(self, app, dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio, is_error_known):
        error_type = "known" if is_error_known else "unknown"
        filename = f"{app}_dvp_results_{error_type}.pkl"
        data_to_save = {
            "dvp_comp_ratio_map": dvp_comp_ratio_map,
            "energy_no_dvfs": energy_no_dvfs,
            "no_dvfs_comp_ratio": no_dvfs_comp_ratio
        }
        with open(filename, 'wb') as f:
            pickle.dump(data_to_save, f)

    def analyze_draw_figure(self, apps, is_error_known):
        for app in apps:
            rho = self.calc_rho(bcet=apps[app][0][2], wcet=apps[app][0][0])
            eta_arr = apps[app][1]
            (dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio) = self.read_output_from_file(app, is_error_known)
            self.plot_avg_max_comp_ratio(app, dvp_comp_ratio_map, no_dvfs_comp_ratio, rho, is_error_known=is_error_known)

    def read_output_from_file(self, app, is_error_known):
        error_type = "known" if is_error_known else "unknown"
        filename = f"{app}_dvp_results_{error_type}.pkl"
        with open(filename, "rb") as f:
            saved_data = pickle.load(f)
            dvp_comp_ratio_map = saved_data["dvp_comp_ratio_map"]
            energy_no_dvfs = saved_data["energy_no_dvfs"]
            no_dvfs_comp_ratio = saved_data["no_dvfs_comp_ratio"]
            return (dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio)

    def plot_avg_max_comp_ratio(self, app, dvp_comp_ratio_map, no_dvfs_comp_ratio, rho,
                                s_B=1.5, is_error_known=False, is_speed_expr=False):

        # Remove eta = 11 only for one specific graph
        if app == "djpeg-h264-stencil":  # change this if needed
            dvp_comp_ratio_map = {
                eta: vals for eta, vals in dvp_comp_ratio_map.items()
                if eta != 11
            }
        etas = sorted(dvp_comp_ratio_map.keys())
        error_type = "known" if is_error_known else "unknown"

        if is_speed_expr:
            error_type = error_type + "-sb"

        # Maximum observed competitive ratio for each eta
        max_ratios = [np.max(dvp_comp_ratio_map[eta]) for eta in etas]

        # No-DVFS reference maximum
        max_no_dvfs = np.max(no_dvfs_comp_ratio)

        # Robustness/theoretical bound values
        bound_vals = [
            self.calc_robustness_bound(
                s_B=s_B,
                rho=rho,
                eta=eta,
                is_error_known=is_error_known
            )
            for eta in etas
        ]


        # Consistency bound only at eta = 1
        consistency_bound = self.calc_consistency_bound(
            s_B=s_B,
            rho=rho,
            eta=1,
            is_error_bound_known=is_error_known
        )

        print(app + " max ratios:", max_ratios)
        print(app + " theoretical bound vals:", bound_vals)
        print(app + " no-scaling max:", max_no_dvfs)
        print(app + " consistency bound at eta=1:", consistency_bound)

        fig, ax = plt.subplots(figsize=(10, 6))

        # LASS maximum curve
        ax.plot(
            etas,
            max_ratios,
            'o-',
            color='tab:red',
            linewidth=2,
            label='LASS'
        )

        # Theoretical robustness bound curve
        ax.plot(
            etas,
            bound_vals,
            's--',
            color='tab:blue',
            linewidth=2,
            label='Theoretical Bound'
        )

        # NO-SCALING maximum line
        ax.axhline(
            y=max_no_dvfs,
            color='tab:green',
            linestyle=':',
            linewidth=2,
            label='NO-SCALING'
        )

        # Axis labels
        ax.set_xlabel(r"$\eta$ (Prediction Error)", fontsize=16)
        ax.set_ylabel("Maximum Competitive Ratio", fontsize=16)

        # X-axis ticks
        ax.set_xticks(etas)
        ax.set_xticklabels(
            [str(int(e)) if e == int(e) else str(e) for e in etas],
            fontsize=13
        )

        # Add NO-SCALING and consistency-bound values to y-axis ticks
        yticks = list(ax.get_yticks())
        yticks.append(max_no_dvfs)
        yticks.append(consistency_bound)

        yticks = sorted(set([round(y, 2) for y in yticks]))

        ax.set_yticks(yticks)
        ax.set_yticklabels(
            [f"{y:.2f}" if y in [round(max_no_dvfs, 2), round(consistency_bound, 2)] else f"{int(y)}"
             for y in yticks],
            fontsize=13
        )

        ax.grid(True)
        ax.legend(loc='lower right', fontsize=14)

        # Use only theoretical bound values as y-axis ticks
        yticks = sorted(set([round(y, 2) for y in bound_vals[:-1] if y >= 0]))
        ax.set_yticks(yticks)

        # Use only theoretical bound values as y-axis ticks,
        # but remove labels that are too close to each other
        raw_yticks = sorted(set([round(y, 2) for y in bound_vals[:-1] if y >= 0]))

        filtered_yticks = []
        min_gap = 8 if max(raw_yticks) > 10 else 0.15  # adjust if needed

        for y in raw_yticks:
            if not filtered_yticks or abs(y - filtered_yticks[-1]) >= min_gap:
                filtered_yticks.append(y)

        # Also keep NO-SCALING value
        filtered_yticks.append(round(max_no_dvfs, 2))

        yticks = sorted(set(filtered_yticks))

        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y:.2f}" for y in yticks], fontsize=13)

        # Set axis range
        y_top = max(max(bound_vals), max(max_ratios), max_no_dvfs)
        if y_top <= 10:
            y_top = math.ceil(y_top * 10) / 10
        else:
            y_top = math.ceil(y_top / 20) * 20

        ax.set_ylim(bottom=0, top=y_top)

        ax.set_ylim(bottom=0, top=y_top)

        plt.tight_layout()

        tok = error_type.split('-')
        error_type_out = tok[0] + '-' + str(s_B)

        plt.savefig(
            "dvp_performance_plot_" + app + "-" + error_type_out + ".png",
            bbox_inches='tight'
        )

        plt.show()
    def multiple_apps_data_gathering(self, benchmarks, apps, is_error_known: True):
        for benchmark in benchmarks:
            benchmark_name = "-".join(benchmark[0])
            eta_arr = benchmark[1]
            rho = 0
            jobs = []
            for benchmark_app in benchmark[0]:
                (wcet, acet, bcet) = apps[benchmark_app]
                jobs += self.generate_job(bcet, acet, wcet, 200000 // len(benchmark))
                rho = max(rho, self.calc_rho(bcet, wcet))
            dvp_comp_ratio_map = {}
            energy_opt = self.calc_energy_for_optimal_offline_execution(jobs)
            energy_no_dvfs = self.calc_energy_for_no_dvfs_execution(jobs)

            for eta in eta_arr:
                if is_error_known:
                    energy_dvp = self.calc_energy_for_dvp_execution_known_error(jobs, min(eta, rho))
                else:
                    energy_dvp = self.calc_energy_for_dvp_execution_unknown_error(jobs, min(eta, rho))

                dvp_comp_ratio_map[eta] = [dvp[1] / opt[1] for dvp, opt in zip(energy_dvp, energy_opt)]
            no_dvfs_comp_ratio = [no_dvfs[1] / opt[1] for no_dvfs, opt in zip(energy_no_dvfs, energy_opt)]
            self.save_outputs_to_file(benchmark_name, dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio, is_error_known)

    def analyze_multiple_app_draw_figure(self, benchmarks, apps, is_error_known):
        for benchmark in benchmarks:
            benchmark_name = "-".join(benchmark[0])
            eta_arr = benchmark[1]
            rho = 0
            for benchmark_app in benchmark[0]:
                (wcet, acet, bcet) = apps[benchmark_app]
                rho = max(rho, self.calc_rho(bcet, wcet))
            (dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio) = self.read_output_from_file(benchmark_name, is_error_known)
            self.plot_avg_max_comp_ratio(benchmark_name, dvp_comp_ratio_map, no_dvfs_comp_ratio, rho, is_error_known=is_error_known)

    def multiple_speed_data_gathering(self, benchmark, apps, is_error_known: True):
        sBs = [1.3, 1.5, 1.8, 2.0]
        benchmark_name = "-".join(benchmark[0])
        eta_arr = benchmark[1]
        rho = 0
        jobs = []
        for benchmark_app in benchmark[0]:
            (wcet, acet, bcet) = apps[benchmark_app]
            jobs += self.generate_job(bcet, acet, wcet, 200000 // len(benchmark))
            rho = max(rho, self.calc_rho(bcet, wcet))
        dvp_comp_ratio_map = {}
        for sB in sBs:
            dvp_comp_ratio_map[sB] = {}
        energy_opt = self.calc_energy_for_optimal_offline_execution(jobs)
        energy_no_dvfs = self.calc_energy_for_no_dvfs_execution(jobs)

        for sB in sBs:
            for eta in eta_arr:
                if is_error_known:
                    energy_dvp = self.calc_energy_for_dvp_execution_known_error(jobs, min(eta, rho), sB)
                else:
                    energy_dvp = self.calc_energy_for_dvp_execution_unknown_error(jobs, min(eta, rho), sB)
                dvp_comp_ratio_map[sB][eta] = [dvp[1] / opt[1] for dvp, opt in zip(energy_dvp, energy_opt)]
        no_dvfs_comp_ratio = [no_dvfs[1] / opt[1] for no_dvfs, opt in zip(energy_no_dvfs, energy_opt)]
        self.save_outputs_to_file(benchmark_name, dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio, is_error_known)

    def analyze_multi_speed_app_draw_figure(self, benchmark, apps, is_error_known):
        sBs = [1.3, 1.5, 1.8, 2.0]
        benchmark_name = "-".join(benchmark[0])
        eta_arr = benchmark[1]
        rho = 0
        for benchmark_app in benchmark[0]:
            (wcet, acet, bcet) = apps[benchmark_app]
            rho = max(rho, self.calc_rho(bcet, wcet))
        (dvp_comp_ratio_map, energy_no_dvfs, no_dvfs_comp_ratio) = self.read_output_from_file(benchmark_name, is_error_known)
        for sB in sBs:
            self.plot_avg_max_comp_ratio(benchmark_name, dvp_comp_ratio_map[sB], no_dvfs_comp_ratio, rho, s_B=sB, is_error_known=is_error_known, is_speed_expr=True)
