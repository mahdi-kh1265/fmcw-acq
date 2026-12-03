function out = read_fmcw(filename, startSample, count, allowIncomplete)
% Load finite MAT or HDF5 capture; MATLAB 1-based sample index.
% HDF5 dimension order is reversed in MATLAB relative to h5py.
if nargin < 2, startSample=1; end
if nargin < 3, count=[]; end
if nargin < 4, allowIncomplete=false; end
[~,~,ext]=fileparts(filename);
if strcmpi(ext,'.mat')
    out=load(filename);
    return
end
if ~strcmpi(ext,'.h5'), error('Use .mat or .h5'); end
if ~logical(h5readatt(filename,'/','complete')) && ~allowIncomplete
    error('Incomplete capture; inspect error and stop_reason attributes');
end
out.fs=double(h5readatt(filename,'/','fs'));
out.units=char(h5readatt(filename,'/','units'));
out.names=jsondecode(char(h5readatt(filename,'/','names_json')));
out.metadata=jsondecode(char(h5readatt(filename,'/','metadata_json')));
info=h5info(filename,'/data'); sz=info.Dataspace.Size;
nCh=numel(out.names);
if sz(1)~=nCh, error('Unexpected HDF5 dimensions'); end
if isempty(count), count=sz(2)-startSample+1; end
if startSample<1 || count<1 || startSample+count-1>sz(2), error('Invalid slice'); end
out.data=h5read(filename,'/data',[1 startSample],[nCh count]).';
trig=double(h5readatt(filename,'/','trigger_index'));
out.t=((startSample-1:startSample+count-2).'-max(trig,0))/out.fs;
% Stream data are transport_counts, not volts. Use calibration metadata
% or fit V/count and offset against known standards before scaling.
end
