function out = read_fmcw(filename, startSample, count, allowIncomplete)
% Load finite MAT or HDF5 capture; MATLAB 1-based sample index.
% HDF5 dimension order is reversed in MATLAB relative to h5py.
if nargin < 2, startSample=1; end
if nargin < 3, count=[]; end
if nargin < 4, allowIncomplete=false; end
[~,~,ext]=fileparts(filename);
if strcmpi(ext,'.mat')
    out=load(filename);
    n = size(out.data, 1);
    [startSample, count] = validateSlice(startSample, count, n);
    rows = startSample:startSample + count - 1;
    out.data = out.data(rows, :);
    out.t = out.t(rows);
    if isfield(out, 'names') && ischar(out.names)
        out.names = cellstr(out.names);
    end
    if isfield(out, 'metadata_json')
        out.metadata = jsondecode(char(out.metadata_json));
    end
    return
end
if ~strcmpi(ext,'.h5'), error('Use .mat or .h5'); end
if ~isComplete(filename) && ~allowIncomplete
    error('Incomplete capture; inspect error and stop_reason attributes');
end
out.fs=double(h5readatt(filename,'/','fs'));
out.units=char(h5readatt(filename,'/','units'));
out.names=jsondecode(char(h5readatt(filename,'/','names_json')));
out.metadata=jsondecode(char(h5readatt(filename,'/','metadata_json')));
info=h5info(filename,'/data'); sz=info.Dataspace.Size;
nCh=numel(out.names);
if sz(1)~=nCh, error('Unexpected HDF5 dimensions'); end
[startSample, count] = validateSlice(startSample, count, sz(2));
out.data=h5read(filename,'/data',[1 startSample],[nCh count]).';
trig=double(h5readatt(filename,'/','trigger_index'));
out.t=((startSample-1:startSample+count-2).'-max(trig,0))/out.fs;
% Stream data are transport_counts, not volts. Use calibration metadata
% or fit V/count and offset against known standards before scaling.
end

function [startSample, count] = validateSlice(startSample, count, n)
validateattributes(startSample, {'numeric'}, {'scalar','integer','positive'});
if isempty(count), count = n - startSample + 1; end
validateattributes(count, {'numeric'}, {'scalar','integer','positive'});
if startSample + count - 1 > n, error('Invalid sample slice'); end
end

function ok = isComplete(filename)
try
    raw = h5readatt(filename, '/', 'complete');
    if isnumeric(raw) || islogical(raw)
        ok = logical(raw);
        return
    elseif ischar(raw) || isstring(raw) || iscellstr(raw)
        ok = strcmpi(strtrim(string(raw)), "TRUE");
        return
    end
catch
end
fid = H5F.open(filename, 'H5F_ACC_RDONLY', 'H5P_DEFAULT');
cleanupFile = onCleanup(@() H5F.close(fid));
aid = H5A.open_by_name(fid, '/', 'complete', 'H5P_DEFAULT', 'H5P_DEFAULT');
cleanupAttr = onCleanup(@() H5A.close(aid));
ok = logical(H5A.read(aid));
end
