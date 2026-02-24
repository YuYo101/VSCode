"""
ISO 532 响度计算 - 使用成熟库函数对比验证
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.io import wavfile
import json

print("=" * 70)
print("ISO 532 响度计算 - 库函数对比验证")
print("=" * 70)

# 检查并尝试导入mosqito
try:
    from mosqito.sound_level_meter.comp_spectrum import comp_spectrum
    from mosqito.loudness.loudness_zwst import loudness_zwst
    HAS_MOSQITO = True
    print("✓ mosqito库已安装")
except ImportError:
    HAS_MOSQITO = False
    print("✗ mosqito库未安装 - 将跳过官方库对比")
    print("  安装命令: pip install mosqito")

print("=" * 70)

# ========== 1. 生成测试信号 ==========
def generate_test_signal(freq=1000, spl_db=60, duration=2.0, sr=48000):
    """生成标准测试信号"""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    p_ref = 2e-5  # 20 µPa
    p_rms = p_ref * 10**(spl_db / 20)
    amplitude = p_rms * np.sqrt(2)

    sig = amplitude * np.sin(2 * np.pi * freq * t)

    actual_rms = np.sqrt(np.mean(sig**2))
    actual_spl = 20 * np.log10(actual_rms / p_ref)

    print(f"\n【测试信号】")
    print(f"  频率: {freq} Hz")
    print(f"  目标SPL: {spl_db} dB")
    print(f"  实际RMS: {actual_rms:.6e} Pa")
    print(f"  实际SPL: {actual_spl:.2f} dB")

    return sig, sr

# ========== 2. 使用scipy计算频谱 ==========
def calculate_spectrum_scipy(sig, sr):
    """使用scipy计算功率谱"""
    print(f"\n【使用scipy.signal.welch计算频谱】")

    # Welch方法计算功率谱密度
    freqs, psd = scipy_signal.welch(
        sig,
        fs=sr,
        nperseg=4096,
        window='hann',
        scaling='density'  # 功率谱密度
    )

    # 转换为功率谱（每个频率bin的功率）
    df = freqs[1] - freqs[0]
    power_spectrum = psd * df

    # 验证Parseval
    time_power = np.mean(sig**2)
    freq_power = np.sum(power_spectrum)

    print(f"  时域功率: {time_power:.6e} Pa²")
    print(f"  频域功率: {freq_power:.6e} Pa²")
    print(f"  Parseval: {freq_power/time_power*100:.1f}%")

    return freqs, power_spectrum

# ========== 3. 使用numpy.fft计算 ==========
def calculate_spectrum_numpy(sig, sr):
    """使用numpy FFT计算频谱"""
    print(f"\n【使用numpy.fft计算频谱】")

    N = len(sig)

    # FFT
    fft_result = np.fft.fft(sig)
    freqs = np.fft.fftfreq(N, 1/sr)

    # 单边功率谱
    power_spectrum = np.zeros(N//2)
    for k in range(N//2):
        mag = np.abs(fft_result[k]) / N
        if k == 0:
            power_spectrum[k] = mag**2
        else:
            power_spectrum[k] = 2 * (mag**2)  # 单边谱

    freqs_positive = freqs[:N//2]

    # 验证Parseval
    time_power = np.mean(sig**2)
    freq_power = np.sum(power_spectrum)

    print(f"  时域功率: {time_power:.6e} Pa²")
    print(f"  频域功率: {freq_power:.6e} Pa²")
    print(f"  Parseval: {freq_power/time_power*100:.1f}%")

    return freqs_positive, power_spectrum

# ========== 4. 映射到临界频带 ==========
def map_to_critical_bands(freqs, power_spectrum):
    """映射到ISO 532临界频带"""
    print(f"\n【映射到临界频带】")

    bark_edges = [
        0, 100, 200, 300, 400, 510, 630, 770, 920, 1080,
        1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400,
        5300, 6400, 7700, 9500, 12000, 15500
    ]

    p_ref = 2e-5
    levels = []
    band_powers = []

    for i in range(len(bark_edges) - 1):
        f_low = bark_edges[i]
        f_high = bark_edges[i + 1]
        f_center = (f_low + f_high) / 2

        mask = (freqs >= f_low) & (freqs < f_high)

        if np.any(mask):
            band_power = np.mean(power_spectrum[mask])
            band_powers.append(band_power)

            if band_power > 0:
                level = 10 * np.log10(band_power / p_ref**2)
            else:
                level = -100

            levels.append(level)

            if i < 5:
                print(f"  Band {i+1} ({f_center:.0f} Hz): {level:.1f} dB SPL")
        else:
            levels.append(-100)
            band_powers.append(0)

    valid_levels = [l for l in levels if l > -50]
    avg_level = np.mean(valid_levels) if valid_levels else -100
    print(f"  平均临界频带级别: {avg_level:.1f} dB SPL")

    return np.array(levels), np.array(band_powers)

# ========== 5. 计算响度 ==========
def calculate_loudness_zwicker(levels):
    """使用Zwicker方法计算响度"""
    print(f"\n【计算响度 (Zwicker方法)】")

    # 听阈
    hearing_threshold = np.array([
        38.6, 22.0, 14.0, 9.0, 6.0, 4.4, 3.0, 2.2, 2.4, 3.5,
        1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
        18.4, 24.0, 27.0, 33.0
    ])

    specific_loudness = np.zeros(len(levels))

    for i in range(len(levels)):
        L = levels[i]
        LTq = hearing_threshold[i]

        if L > LTq:
            deltaL = L - LTq
            S = 2**(0.23 * deltaL / 10) - 1

            if S > 0:
                N_specific = 0.08 * S**0.8
                specific_loudness[i] = N_specific

    total_loudness = np.sum(specific_loudness)

    # 转换为phon
    if total_loudness >= 1:
        loudness_level = 40 + 10 * np.log2(total_loudness)
    elif total_loudness > 0:
        loudness_level = 40 * (total_loudness + 0.0005)**0.35
    else:
        loudness_level = 0

    print(f"  特定响度 (前5): {specific_loudness[:5]}")
    print(f"  总响度: {total_loudness:.4f} sone")
    print(f"  响度级: {loudness_level:.1f} phon")

    return total_loudness, specific_loudness, loudness_level

# ========== 6. 使用mosqito库 ==========
def calculate_loudness_mosqito(sig, sr):
    """使用mosqito官方库计算"""
    if not HAS_MOSQITO:
        return None, None

    print(f"\n【使用MOSQITO官方库】")

    try:
        # 计算1/3倍频程谱
        spec, freqs = comp_spectrum(sig, sr, db=False)

        # Zwicker稳态响度
        N, N_specific, bark_axis = loudness_zwst(spec, freqs)

        print(f"  MOSQITO响度: {N:.4f} sone")

        # 转换为phon
        if N >= 1:
            loudness_level = 40 + 10 * np.log2(N)
        else:
            loudness_level = 40 * (N + 0.0005)**0.35

        print(f"  MOSQITO响度级: {loudness_level:.1f} phon")

        return N, N_specific
    except Exception as e:
        print(f"  MOSQITO计算出错: {e}")
        return None, None

# ========== 主测试流程 ==========
def main():
    # 生成测试信号
    test_freq = 1000
    test_spl = 60
    sig, sr = generate_test_signal(test_freq, test_spl)

    # 保存WAV文件
    filename = f"test_{test_freq}Hz_{test_spl}dB.wav"
    sig_normalized = sig / np.max(np.abs(sig)) * 0.9
    wavfile.write(filename, sr, (sig_normalized * 32767).astype(np.int16))
    print(f"\n已保存测试文件: {filename}")

    # 方法1: scipy.signal.welch
    print("\n" + "="*70)
    print("方法1: scipy.signal.welch")
    print("="*70)
    freqs_welch, power_welch = calculate_spectrum_scipy(sig, sr)
    levels_welch, powers_welch = map_to_critical_bands(freqs_welch, power_welch)
    loudness_welch, specific_welch, level_welch = calculate_loudness_zwicker(levels_welch)

    # 方法2: numpy.fft
    print("\n" + "="*70)
    print("方法2: numpy.fft")
    print("="*70)
    freqs_numpy, power_numpy = calculate_spectrum_numpy(sig, sr)
    levels_numpy, powers_numpy = map_to_critical_bands(freqs_numpy, power_numpy)
    loudness_numpy, specific_numpy, level_numpy = calculate_loudness_zwicker(levels_numpy)

    # 方法3: mosqito
    print("\n" + "="*70)
    print("方法3: MOSQITO官方库")
    print("="*70)
    loudness_mosqito, specific_mosqito = calculate_loudness_mosqito(sig, sr)

    # 汇总结果
    print("\n" + "="*70)
    print("【结果对比】")
    print("="*70)

    results = {
        "test_signal": {
            "frequency": test_freq,
            "spl_db": test_spl,
            "duration": 2.0,
            "sample_rate": sr
        },
        "method_welch": {
            "avg_band_level": float(np.mean([l for l in levels_welch if l > -50])),
            "loudness_sone": float(loudness_welch),
            "loudness_phon": float(level_welch),
            "band_levels": levels_welch.tolist(),
            "specific_loudness": specific_welch.tolist()
        },
        "method_numpy_fft": {
            "avg_band_level": float(np.mean([l for l in levels_numpy if l > -50])),
            "loudness_sone": float(loudness_numpy),
            "loudness_phon": float(level_numpy),
            "band_levels": levels_numpy.tolist(),
            "specific_loudness": specific_numpy.tolist()
        }
    }

    if loudness_mosqito is not None:
        results["method_mosqito"] = {
            "loudness_sone": float(loudness_mosqito)
        }

    # 保存结果
    with open('loudness_comparison.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n方法1 (scipy.welch):")
    print(f"  平均临界频带级别: {results['method_welch']['avg_band_level']:.1f} dB SPL")
    print(f"  响度: {results['method_welch']['loudness_sone']:.4f} sone")

    print(f"\n方法2 (numpy.fft):")
    print(f"  平均临界频带级别: {results['method_numpy_fft']['avg_band_level']:.1f} dB SPL")
    print(f"  响度: {results['method_numpy_fft']['loudness_sone']:.4f} sone")

    if loudness_mosqito is not None:
        print(f"\n方法3 (MOSQITO):")
        print(f"  响度: {loudness_mosqito:.4f} sone")

    print(f"\n结果已保存到: loudness_comparison.json")
    print(f"测试音频: {filename}")
    print("\n请在网页中上传这个测试文件进行对比！")

if __name__ == "__main__":
    main()
