% Set the filename to an existing capture. No hardware connection required.
filename = 'runs/test_001.h5';
% Set a bounded range before opening a long DMA or streaming record.
firstSample = 1;
sampleCount = [];  % Empty loads through the end. Set a count for long records.
out = read_fmcw(filename, firstSample, sampleCount);
figure;
plot(out.t * 1e3, double(out.data));
xlabel('Time (ms)'); ylabel(out.units);
legend(string(out.names), 'Interpreter', 'none'); grid on;

% Complex I/Q spectrum, if the channels are present.
names = strtrim(string(out.names));
i = find(names == "I", 1); q = find(names == "Q", 1);
if ~isempty(i) && ~isempty(q)
    z = double(out.data(:,i)) + 1j * double(out.data(:,q));
    n = numel(z);
    if n >= 4
        w = 0.5 - 0.5*cos(2*pi*(0:n-1)'/(n-1));
        Z = fftshift(fft((z-mean(z)).*w))/sum(w);
        f = (-floor(n/2):ceil(n/2)-1)'*out.fs/n;
        figure;
        plot(f/1e3, 20*log10(max(abs(Z), 1e-15)));
        xlabel('Beat frequency (kHz)');
        ylabel(['Magnitude (dB re 1 ' char(out.units) ')']); grid on;
    end
end
