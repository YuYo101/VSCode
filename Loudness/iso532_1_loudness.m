function [N, N_specific, bark_axis] = iso532_1_loudness(signal, fs, method)
% ISO532_1_LOUDNESS Calculate loudness according to ISO 532-1
%
% Inputs:
%   signal - Input signal (mono audio)
%   fs     - Sampling frequency in Hz
%   method - 'stationary' for steady-state or 'time-varying' for dynamic
%
% Outputs:
%   N          - Total loudness in sones
%   N_specific - Specific loudness in sones/Bark
%   bark_axis  - Critical band rate axis in Bark (0.1 Bark resolution)
%
% Reference: ISO 532-1:2017 - Acoustics - Methods for calculating loudness

    if nargin < 3
        method = 'stationary';
    end

    % Validate inputs
    if ~isvector(signal)
        error('Signal must be a vector (mono audio)');
    end

    signal = signal(:); % Ensure column vector

    % Select method
    switch lower(method)
        case 'stationary'
            [N, N_specific, bark_axis] = loudness_stationary(signal, fs);
        case 'time-varying'
            [N, N_specific, bark_axis] = loudness_time_varying(signal, fs);
        otherwise
            error('Method must be either ''stationary'' or ''time-varying''');
    end
end

%% Stationary (Zwicker) Method
function [N, N_specific, bark_axis] = loudness_stationary(signal, fs)
    % Calculate third-octave band levels
    [third_oct_levels, center_freqs] = calculate_third_octave_bands(signal, fs);

    % Convert to specific loudness pattern
    bark_axis = 0.1:0.1:24; % Bark scale from 0.1 to 24 Bark
    N_specific = calculate_specific_loudness_stationary(third_oct_levels, center_freqs, bark_axis);

    % Integrate specific loudness to get total loudness
    % N = integral of N' over critical band rate (Bark)
    N = sum(N_specific) * 0.1; % Sum with delta_z = 0.1 Bark
end

%% Time-Varying Method
function [N, N_specific, bark_axis] = loudness_time_varying(signal, fs)
    % Frame-based processing for time-varying signals
    frame_size = round(0.002 * fs); % 2 ms frames as per ISO 532-1
    hop_size = frame_size; % Non-overlapping frames

    num_frames = floor(length(signal) / hop_size);
    bark_axis = 0.1:0.1:24;

    N = zeros(num_frames, 1);
    N_specific = zeros(num_frames, length(bark_axis));

    % Temporal weighting (attack/decay characteristics)
    tau_attack = 0.005;  % 5 ms attack time
    tau_decay = 0.070;   % 70 ms decay time

    N_prev = zeros(size(bark_axis));

    for frame_idx = 1:num_frames
        start_idx = (frame_idx - 1) * hop_size + 1;
        end_idx = min(start_idx + frame_size - 1, length(signal));
        frame = signal(start_idx:end_idx);

        % Calculate instantaneous specific loudness
        [third_oct_levels, center_freqs] = calculate_third_octave_bands(frame, fs);
        N_inst = calculate_specific_loudness_stationary(third_oct_levels, center_freqs, bark_axis);

        % Apply temporal weighting (attack/decay)
        dt = hop_size / fs;
        N_curr = zeros(size(bark_axis));
        for i = 1:length(bark_axis)
            if N_inst(i) > N_prev(i)
                % Attack
                alpha = 1 - exp(-dt / tau_attack);
            else
                % Decay
                alpha = 1 - exp(-dt / tau_decay);
            end
            N_curr(i) = N_prev(i) + alpha * (N_inst(i) - N_prev(i));
        end

        N_specific(frame_idx, :) = N_curr;
        N(frame_idx) = sum(N_curr) * 0.1; % Integrate over Bark scale
        N_prev = N_curr;
    end
end

%% Calculate Third-Octave Band Levels
function [levels_dB, center_freqs] = calculate_third_octave_bands(signal, fs)
    % Standard third-octave center frequencies (25 Hz to 12.5 kHz)
    center_freqs = [25 31.5 40 50 63 80 100 125 160 200 250 315 400 500 ...
                    630 800 1000 1250 1600 2000 2500 3150 4000 5000 6300 ...
                    8000 10000 12500];

    num_bands = length(center_freqs);
    levels_dB = zeros(num_bands, 1);

    % Design third-octave filters
    for band = 1:num_bands
        fc = center_freqs(band);

        % Third-octave bandwidth
        f_lower = fc / (2^(1/6));
        f_upper = fc * (2^(1/6));

        % Skip if outside Nyquist range
        if f_upper >= fs/2
            levels_dB(band) = -100; % Very low level
            continue;
        end

        % Design bandpass filter
        [b, a] = butter(3, [f_lower f_upper] / (fs/2), 'bandpass');

        % Filter signal
        filtered = filter(b, a, signal);

        % Calculate RMS level in dB SPL (assume full scale = 94 dB SPL)
        rms_val = sqrt(mean(filtered.^2));
        levels_dB(band) = 20 * log10(rms_val + eps) + 94; % Convert to dB SPL
    end
end

%% Calculate Specific Loudness (Stationary Method)
function N_specific = calculate_specific_loudness_stationary(levels_dB, center_freqs, bark_axis)
    % Convert third-octave levels to specific loudness pattern
    N_specific = zeros(size(bark_axis));

    % Convert frequency to Bark scale
    freq_bark = freq_to_bark(center_freqs);

    % Interpolate and apply loudness function
    for i = 1:length(bark_axis)
        z = bark_axis(i);

        % Find contribution from each frequency band
        contributions = zeros(size(center_freqs));
        for band = 1:length(center_freqs)
            % Distance from current bark value
            delta_z = abs(z - freq_bark(band));

            % Spreading function (simplified)
            if delta_z < 1.0
                weight = 1 - 0.5 * delta_z;
            else
                weight = 0;
            end

            % Convert dB level to specific loudness
            L = levels_dB(band);

            % Loudness function (simplified ISO 532-1 model)
            if L > 40
                s = 0.08 * (2.^((L - 40) / 10) - 1); % Sones per Bark
            else
                s = 0;
            end

            contributions(band) = s * weight;
        end

        N_specific(i) = sum(contributions);
    end
end

%% Frequency to Bark Conversion
function bark = freq_to_bark(freq_hz)
    % Zwicker & Terhardt (1980) formula
    bark = 13 * atan(0.00076 * freq_hz) + 3.5 * atan((freq_hz / 7500).^2);
end

%% Bark to Frequency Conversion
function freq_hz = bark_to_freq(bark)
    % Approximate inverse (iterative solution)
    freq_hz = zeros(size(bark));
    for i = 1:length(bark)
        % Initial guess
        f = bark(i) * 600;

        % Newton-Raphson iteration
        for iter = 1:10
            z_est = freq_to_bark(f);
            dz = bark(i) - z_est;

            % Numerical derivative
            df = 0.01;
            dz_df = (freq_to_bark(f + df) - z_est) / df;

            f = f + dz / dz_df;

            if abs(dz) < 0.001
                break;
            end
        end

        freq_hz(i) = f;
    end
end
