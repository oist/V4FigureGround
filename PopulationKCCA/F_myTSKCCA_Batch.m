% F_myTSKCCA_Batch

thisdir = fileparts(mfilename('fullpath'));
addpath(thisdir);
addpath(fullfile(thisdir, 'third_party', 'TSKCCA')); % put your downloaded TSKCCA folder here 

inputdatafile = fullfile(thisdir, '..', '..', 'Data', 'KCCA', 'kcca_inputs.mat');
outputdatafolder = fullfile(thisdir, '..', '..', 'TestOut', filesep);

P.kernel_sigma = '';% sigma is determined by the data
P.TSKCCA.No_Cmb = 1;
P.TSKCCA.c1= 10; %1.8; %sparse parameter for kernel selection
P.TSKCCA.c2= 10; %1.8;
P.TSKCCA.kappa= 0.00001;%0.02; %regularization parameter for KCCA
P.TSKCCA.frovnormalization = true; 

P.matfile = inputdatafile;
P.latents = [1,2,3,4,5]; % [] loads all latents. Example: [1 2]


% 1d kernels 
P.outputfilename=[outputdatafolder, 'lat5_close.mat'] ;
P.targetfeatures = {'closure'};
P.TSKCCA.No_Prj = 1; % the number of canonical variables
F_myTSKCCA( P);


P.outputfilename=[outputdatafolder, 'lat5_symmet.mat'] ;
P.targetfeatures = {'normalized_symmetry'};
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA( P);

% 2d kernels 
P.curve_err_thres = 0.025; % For raw err threshold of fit curvature 
P.hist_n_crv = 15; % number of curvature bins for all_curvature
P.hist_n_ori = 18; % number of orientation bins for all_orientation. features.oris overrides this when present

P.outputfilename=[outputdatafolder, 'lat5_allcrv.mat'] ;
P.targetfeatures = {'all_curvature'} ;
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA2( P);

P.outputfilename=[outputdatafolder, 'lat5_allori.mat'] ;
P.targetfeatures = {'all_orientation'} ;
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA2( P);

