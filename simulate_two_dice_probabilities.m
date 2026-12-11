function [results_table, sim_info] = simulate_two_dice_probabilities(varargin)
%SIMULATE_TWO_DICE_PROBABILITIES Monte Carlo estimation of two-dice event probabilities.
%
%   [results_table, sim_info] = simulate_two_dice_probabilities()
%   [results_table, sim_info] = simulate_two_dice_probabilities(n_values, Name, Value)
%
%   Estimates relative frequencies P(E) = lim_{n -> inf} (n_E / n) for two fair
%   6-sided dice (d1, d2) along a single growing sample path (nested prefixes):
%     A: d1 + d2 == 5   (exact: 4/36  = 1/9  ~= 0.1111)
%     B: d1 == d2       (exact: 6/36  = 1/6  ~= 0.1667)
%     C: d1 > d2        (exact: 15/36 = 5/12 ~= 0.4167)
%
%   Note: Because checkpoints share a single growing sequence (1:n), estimates
%   across n_values are positively correlated (matching pathwise convergence).
%
%   Optional Positional Input:
%     n_values         - Positive integer vector of trial counts
%                        (default: [1000, 5000, 10000]).
%
%   Name-Value Parameters:
%     'Seed'           - Non-negative integer (< 2^32), 'shuffle', or [] to use
%                        the global RNG stream unchanged (default: 42).
%     'PlotConvergence'- Logical scalar to plot cumulative convergence (default: true).
%     'Verbose'        - Logical scalar to print formatted console table (default: true).
%
%   Outputs:
%     results_table    - Tidy MATLAB table of empirical vs. theoretical statistics.
%     sim_info         - Struct with metadata, timing, diagnostics, and FigureHandle.

    t_start = tic;

    % 1. Parse and validate inputs (R2016b-R2025b compatible)
    p = inputParser;
    p.FunctionName = mfilename;
    addOptional(p, 'n_values', [1000, 5000, 10000], @validate_n_values);
    addParameter(p, 'Seed', 42, @validate_seed);
    addParameter(p, 'PlotConvergence', true, @validate_flag);
    addParameter(p, 'Verbose', true, @validate_flag);
    parse(p, varargin{:});

    % Deduplicate, sort ascending, and cast to double column vector
    n_col = unique(double(p.Results.n_values(:)), 'sorted');
    n_max = n_col(end);
    seed_arg = p.Results.Seed;
    plot_flag = logical(p.Results.PlotConvergence);
    verbose_flag = logical(p.Results.Verbose);

    event_names = {'A'; 'B'; 'C'};
    num_n = numel(n_col);
    num_events = numel(event_names);

    % 2. Configure isolated RNG stream (does not mutate MATLAB's global RNG state)
    if isnumeric(seed_arg) && isempty(seed_arg)
        stream = RandStream.getGlobalStream();
    elseif isnumeric(seed_arg)
        stream = RandStream('mt19937ar', 'Seed', double(seed_arg));
    else
        stream = RandStream('mt19937ar', 'Seed', char(seed_arg));
    end

    % 3. Exact theoretical probabilities derived programmatically from 6x6 sample space
    P_theory = reshape(compute_theoretical_probabilities(), 1, []);

    % 4. Single-pass uint8 draw (1 byte/element; max(d1 + d2) = 12 << 255)
    rolls = randi(stream, 6, n_max, 2, 'uint8');

    % 5. Memory-optimal branching: avoid 24*n_max double cumsum when plotting is disabled
    if plot_flag
        d1 = rolls(:, 1);
        d2 = rolls(:, 2);
        events = [(d1 + d2) == 5, d1 == d2, d1 > d2]; % n_max-by-3 logical
        cum_counts = cumsum(events, 1);              % explicit dim=1 -> n_max-by-3 double
        counts_at_n = cum_counts(n_col, :);

        raw_grid = round(logspace(0, log10(n_max), min(n_max, 1000))).';
        idx_grid = unique([min(max(raw_grid, 1), n_max); n_col]);
        p_running = cum_counts(idx_grid, :) ./ idx_grid;
    else
        counts_at_n = zeros(num_n, num_events);
        running_counts = zeros(1, num_events);
        seg_start = 1;
        for k = 1:num_n
            seg_end = n_col(k);
            d1_seg = rolls(seg_start:seg_end, 1);
            d2_seg = rolls(seg_start:seg_end, 2);
            running_counts = running_counts + [ ...
                sum((d1_seg + d2_seg) == 5), ...
                sum(d1_seg == d2_seg), ...
                sum(d1_seg > d2_seg) ...
            ];
            counts_at_n(k, :) = running_counts;
            seg_start = seg_end + 1;
        end
    end

    % 6. Empirical probabilities and statistical error metrics (num_n-by-3 double)
    P_hat = counts_at_n ./ n_col;
    abs_err = abs(P_hat - P_theory);
    std_err = sqrt(P_theory .* (1 - P_theory) ./ n_col);
    z_score = (P_hat - P_theory) ./ std_err;

    % 7. Package into a tidy MATLAB table with valid identifier VariableNames
    results_table = table( ...
        repelem(n_col, num_events), ...
        repmat(categorical(event_names), num_n, 1), ...
        repmat(P_theory(:), num_n, 1), ...
        reshape(P_hat.', [], 1), ...
        reshape(abs_err.', [], 1), ...
        reshape(std_err.', [], 1), ...
        reshape(z_score.', [], 1), ...
        'VariableNames', {'n', 'Event', 'P_Theory', 'P_Hat', 'AbsError', 'StdError', 'ZScore'} ...
    );

    elapsed_sec = toc(t_start);
    max_abs_z = max(abs(results_table.ZScore));
    sim_info = struct( ...
        'Seed', stream.Seed, ...
        'Algorithm', stream.Type, ...
        'NValues', n_col.', ...
        'PTheory', P_theory, ...
        'MaxAbsZ', max_abs_z, ...
        'Passed3Sigma', max_abs_z < 3, ...
        'ElapsedSec', elapsed_sec, ...
        'FigureHandle', [] ...
    );

    % 8. Optional formatted console report and convergence visualization
    if verbose_flag
        print_results_table(results_table, sim_info);
    end

    if plot_flag
        sim_info.FigureHandle = plot_convergence(idx_grid, p_running, P_theory, event_names, n_col, P_hat);
    end
end

% ======================== Local Helper Functions =========================

function tf = validate_n_values(x)
    tf = isnumeric(x) && ~isempty(x) && isvector(x) && isreal(x) && ...
         all(isfinite(x)) && all(x >= 1) && ...
         (isinteger(x) || all(floor(x) == x)) && ...
         all(double(x) <= flintmax);
end

function tf = validate_seed(x)
    if isnumeric(x) && isempty(x)
        tf = true;
    elseif ischar(x) || (isstring(x) && isscalar(x))
        tf = strcmpi(x, 'shuffle');
    else
        tf = isnumeric(x) && isscalar(x) && isreal(x) && isfinite(x) && ...
             x >= 0 && double(x) < 2^32 && (isinteger(x) || floor(x) == x);
    end
end

function tf = validate_flag(x)
    tf = isscalar(x) && (islogical(x) || ...
         (isnumeric(x) && isreal(x) && (x == 0 || x == 1)));
end

function P_theory = compute_theoretical_probabilities()
    [g1, g2] = ndgrid(1:6, 1:6);
    P_theory = [ ...
        mean((g1(:) + g2(:)) == 5), ...
        mean(g1(:) == g2(:)), ...
        mean(g1(:) > g2(:)) ...
    ];
    assert(all(abs(P_theory - [1/9, 1/6, 5/12]) < 1e-12), ...
        'Sample-space theoretical probabilities do not match exact rationals.');
end

function print_results_table(results_table, sim_info)
    header = sprintf('%-8s | %-5s | %-10s | %-10s | %-10s | %-10s | %-8s', ...
        'n', 'Event', 'P_Theory', 'P_Hat', '|Error|', 'SE', 'Z-Score');
    divider = repmat('-', 1, numel(header));

    fprintf('%s\n%s\n', header, divider);
    for k = 1:height(results_table)
        fprintf('%-8d | %-5s | %-10.4f | %-10.4f | %-10.4f | %-10.4f | %+8.2f\n', ...
            results_table.n(k), ...
            char(results_table.Event(k)), ...
            results_table.P_Theory(k), ...
            results_table.P_Hat(k), ...
            results_table.AbsError(k), ...
            results_table.StdError(k), ...
            results_table.ZScore(k));
    end
    fprintf('%s\n', divider);
    fprintf('Seed: %u (%s) | Max |Z| = %.2f (<=3 sigma: %s) | Elapsed: %.4f s\n', ...
        sim_info.Seed, sim_info.Algorithm, sim_info.MaxAbsZ, ...
        mat2str(sim_info.Passed3Sigma), sim_info.ElapsedSec);
end

function fig = plot_convergence(idx_grid, p_running, P_theory, event_names, n_col, P_hat)
    n_max = idx_grid(end);
    fig = figure('Name', 'Two-Dice Monte Carlo Convergence', 'Color', 'w');
    titles = {'Event A: d1 + d2 == 5', 'Event B: d1 == d2', 'Event C: d1 > d2'};

    for j = 1:numel(event_names)
        subplot(3, 1, j);
        hold on;

        % 95% theoretical confidence band: P_theory +/- 1.96 * SE(n)
        has_band = numel(idx_grid) >= 2;
        if has_band
            se_curve = sqrt(P_theory(j) * (1 - P_theory(j)) ./ idx_grid);
            ci_upper = min(1, P_theory(j) + 1.96 * se_curve);
            ci_lower = max(0, P_theory(j) - 1.96 * se_curve);
            h_ci = fill([idx_grid; flipud(idx_grid)], [ci_upper; flipud(ci_lower)], ...
                [0.85, 0.90, 0.98], 'EdgeColor', 'none', 'FaceAlpha', 0.6);
        end

        h_emp = plot(idx_grid, p_running(:, j), 'b-', 'LineWidth', 1.2);
        h_theo = plot([1, max(2, n_max)], [P_theory(j), P_theory(j)], 'r--', 'LineWidth', 1.2);
        h_chk = plot(n_col, P_hat(:, j), 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 5);
        hold off;

        set(gca, 'XScale', 'log');
        grid on;
        xlim([1, max(2, n_max)]);
        ylim([max(0, P_theory(j) - 0.25), min(1, P_theory(j) + 0.25)]);
        ylabel(sprintf('P(%s)', event_names{j}));
        title(sprintf('%s (Exact = %.4f)', titles{j}, P_theory(j)));

        if j == 1
            if has_band
                legend([h_emp, h_theo, h_ci, h_chk], ...
                    {'Empirical', 'Theoretical', '95% CI Band', 'Checkpoints'}, ...
                    'Location', 'northeast');
            else
                legend([h_emp, h_theo, h_chk], ...
                    {'Empirical', 'Theoretical', 'Checkpoints'}, ...
                    'Location', 'northeast');
            end
        end
    end
    xlabel('Number of Trials (n)');
end
