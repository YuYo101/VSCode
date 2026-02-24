"""
ISO 532 响度计算 - 标准测试与验证
生成测试信号，使用mosqito库计算响度作为参考
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import json

# 生成测试信号
def generate_test_signal(frequency=1000, duration=2.0, spl_db=60, sample_rate=48000):
    """
    生成指定声压级的正弦波测试信号

    Parameters:
    -----------
    frequency : float
        频率 (Hz)
    duration : float
        时长 (秒)
    spl_db : float
        目标声压级 (dB SPL)
    sample_rate : int
        采样率 (Hz)

    Returns:
    --------
    signal : array
        声压信号 (Pa)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # 计算对应的声压幅度
    p_ref = 2e-5  # 参考声压 20 µPa
    # SPL = 20*log10(p_rms / p_ref)
    # p_rms = p_ref * 10^(SPL/20)
    p_rms = p_ref * 10**(spl_db / 20)

    # 正弦波幅度 = sqrt(2) * RMS
    amplitude = p_rms * np.sqrt(2)

    # 生成正弦波
    signal = amplitude * np.sin(2 * np.pi * frequency * t)

    # 验证RMS
    actual_rms = np.sqrt(np.mean(signal**2))
    actual_spl = 20 * np.log10(actual_rms / p_ref)

    print(f"\n=== 信号生成 ===")
    print(f"频率: {frequency} Hz")
    print(f"时长: {duration} s")
    print(f"目标声压级: {spl_db} dB SPL")
    print(f"实际RMS: {actual_rms:.6e} Pa")
    print(f"实际声压级: {actual_spl:.2f} dB SPL")

    return signal, sample_rate


# 手动FFT验证
def verify_fft_energy(signal):
    """验证FFT能量守恒（Parseval定理）"""
    N = len(signal)

    # 时域能量
    time_energy = np.mean(signal**2)

    # 频域能量
    fft_result = np.fft.fft(signal)

    # 单边谱能量
    freq_energy = 0
    for k in range(N // 2 + 1):
        mag = np.abs(fft_result[k]) / N
        if k == 0 or k == N // 2:
            freq_energy += mag**2
        else:
            freq_energy += 2 * (mag**2)

    # 注意：这里不需要再除以2，因为mag是幅度，mag^2就是功率

    print(f"\n=== Parseval验证 ===")
    print(f"时域平均功率: {time_energy:.6e} Pa²")
    print(f"频域平均功率: {freq_energy:.6e} Pa²")
    print(f"能量守恒: {freq_energy/time_energy*100:.1f}%")

    return time_energy, freq_energy


# 计算临界频带级别
def calculate_critical_band_levels(signal, sample_rate):
    """计算ISO 532临界频带声压级"""

    # ISO 532-1 临界频带边界
    bark_edges = [
        0, 100, 200, 300, 400, 510, 630, 770, 920, 1080,
        1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400,
        5300, 6400, 7700, 9500, 12000, 15500
    ]

    # 计算FFT
    N = len(signal)
    fft_result = np.fft.fft(signal)
    freqs = np.fft.fftfreq(N, 1/sample_rate)

    # 计算单边功率谱
    power_spectrum = np.zeros(N//2)
    for k in range(N//2):
        mag = np.abs(fft_result[k]) / N
        if k == 0:
            power_spectrum[k] = mag**2
        else:
            # 单边谱：乘以2
            power_spectrum[k] = 2 * (mag**2)

    freqs_positive = freqs[:N//2]

    # 映射到临界频带
    p_ref = 2e-5
    levels = []

    print(f"\n=== 临界频带分析 ===")

    for i in range(len(bark_edges) - 1):
        f_low = bark_edges[i]
        f_high = bark_edges[i + 1]
        f_center = (f_low + f_high) / 2

        # 找到频带内的bin
        mask = (freqs_positive >= f_low) & (freqs_positive < f_high)

        if np.any(mask):
            # 频带内平均功率
            band_power = np.mean(power_spectrum[mask])

            # 转换为dB SPL
            if band_power > 0:
                level = 10 * np.log10(band_power / p_ref**2)
            else:
                level = -100

            levels.append(level)

            if i < 5:  # 打印前5个
                print(f"Band {i+1} ({f_center:.0f} Hz): {level:.1f} dB SPL, power={band_power:.2e}")
        else:
            levels.append(-100)

    avg_level = np.mean([l for l in levels if l > -50])
    print(f"平均临界频带级别: {avg_level:.1f} dB SPL")

    return np.array(levels)


# 计算ISO 532响度
def calculate_loudness_manual(levels):
    """手动计算ISO 532响度"""

    # 听阈 (dB SPL)
    hearing_threshold = np.array([
        38.6, 22.0, 14.0, 9.0, 6.0, 4.4, 3.0, 2.2, 2.4, 3.5,
        1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
        18.4, 24.0, 27.0, 33.0
    ])

    specific_loudness = np.zeros_like(levels)

    for i in range(len(levels)):
        L = levels[i]
        LTq = hearing_threshold[i]

        if L > LTq:
            deltaL = L - LTq
            S = 2**(0.23 * deltaL / 10) - 1

            if S > 0:
                N_specific = 0.08 * S**0.8
                specific_loudness[i] = N_specific

    # 积分
    total_loudness = np.sum(specific_loudness)

    print(f"\n=== 响度计算 ===")
    print(f"特定响度平均: {np.mean(specific_loudness):.4f} sone/Bark")
    print(f"特定响度最大: {np.max(specific_loudness):.4f} sone/Bark")
    print(f"总响度: {total_loudness:.2f} sone")

    # 转换为phon
    if total_loudness >= 1:
        loudness_level = 40 + 10 * np.log2(total_loudness)
    else:
        loudness_level = 40 * (total_loudness + 0.0005)**0.35

    print(f"响度级: {loudness_level:.1f} phon")

    return total_loudness, specific_loudness


# 使用mosqito库计算（如果安装了）
def calculate_loudness_mosqito(signal, sample_rate):
    """使用mosqito库计算ISO 532响度"""
    try:
        from mosqito.sound_level_meter.comp_spectrum import comp_spectrum
        from mosqito.loudness.loudness_zwst import loudness_zwst

        print(f"\n=== MOSQITO库计算 ===")

        # 计算1/3倍频程谱
        spec, freqs = comp_spectrum(signal, sample_rate, db=False)

        # 计算Zwicker稳态响度
        N, N_specific, bark_axis = loudness_zwst(spec, freqs)

        print(f"MOSQITO响度: {N:.2f} sone")

        return N, N_specific

    except ImportError:
        print("mosqito库未安装，跳过")
        print("安装命令: pip install mosqito")
        return None, None


# 主函数
def main():
    print("=" * 60)
    print("ISO 532 响度计算 - 标准测试")
    print("=" * 60)

    # 生成多个测试信号
    test_cases = [
        {"freq": 1000, "spl": 40, "desc": "1kHz 40dB (静音)"},
        {"freq": 1000, "spl": 60, "desc": "1kHz 60dB (正常对话)"},
        {"freq": 1000, "spl": 80, "desc": "1kHz 80dB (较响)"},
    ]

    results = []

    for test in test_cases:
        print("\n" + "="*60)
        print(f"测试: {test['desc']}")
        print("="*60)

        # 生成信号
        signal, sr = generate_test_signal(
            frequency=test['freq'],
            duration=2.0,
            spl_db=test['spl'],
            sample_rate=48000
        )

        # 保存为WAV文件
        filename = f"test_{test['freq']}Hz_{test['spl']}dB.wav"
        # 归一化到int16范围（保持相对幅度）
        signal_normalized = signal / np.max(np.abs(signal)) * 0.9
        wavfile.write(filename, sr, (signal_normalized * 32767).astype(np.int16))
        print(f"已保存: {filename}")

        # FFT验证
        time_energy, freq_energy = verify_fft_energy(signal)

        # 计算临界频带
        levels = calculate_critical_band_levels(signal, sr)

        # 计算响度
        loudness, specific = calculate_loudness_manual(levels)

        # MOSQITO计算
        mosqito_loudness, _ = calculate_loudness_mosqito(signal, sr)

        results.append({
            "test": test['desc'],
            "freq": test['freq'],
            "spl": test['spl'],
            "rms": float(np.sqrt(np.mean(signal**2))),
            "loudness_manual": float(loudness),
            "loudness_mosqito": float(mosqito_loudness) if mosqito_loudness else None,
            "avg_band_level": float(np.mean([l for l in levels if l > -50])),
            "parseval_percent": float(freq_energy / time_energy * 100)
        })

    # 输出JSON供JavaScript对比
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*60)
    print("测试完成！结果已保存到 test_results.json")
    print("="*60)

    # 总结
    print("\n=== 测试总结 ===")
    for r in results:
        print(f"\n{r['test']}:")
        print(f"  手动计算响度: {r['loudness_manual']:.2f} sone")
        if r['loudness_mosqito']:
            print(f"  MOSQITO响度: {r['loudness_mosqito']:.2f} sone")
        print(f"  Parseval验证: {r['parseval_percent']:.1f}%")


if __name__ == "__main__":
    main()
