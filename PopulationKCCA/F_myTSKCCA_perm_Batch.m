% F_myTSKCCA_perm_Batch
% Same input, features, and latent selection as F_myTSKCCA_Batch, with stimulus permutation of the neural kernel.

thisdir = fileparts(mfilename('fullpath'));
addpath(thisdir);
addpath(fullfile(thisdir, 'third_party', 'TSKCCA'));

inputdatafile = fullfile(thisdir, '..', '..', 'Data', 'KCCA', 'kcca_inputs.mat');
outputdatafolder = fullfile(thisdir, '..', '..', 'TestOut', filesep);

P.kernel_sigma = '';
P.TSKCCA.No_Cmb = 1;
P.TSKCCA.c1= 10; 
P.TSKCCA.c2= 10; 
P.TSKCCA.kappa= 0.00001;
P.TSKCCA.frovnormalization = true; 

P.matfile = inputdatafile;
P.latents = [1,2,3,4,5]; 
P.num_perm = 1000;

Din = load(P.matfile);
nstim = size(Din.Out.Mus, 2);
rng('shuffle');
indices = zeros(P.num_perm, nstim);
for i=1:P.num_perm
    indices(i, :)=randperm(nstim);
end


% 1d kernels 
P.outputfilename=[outputdatafolder, 'lat5_perm_close.mat'] ;
P.targetfeatures = {'closure'};
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA_perm( P, indices);

P.outputfilename=[outputdatafolder, 'lat5_perm_symmet.mat'] ;
P.targetfeatures = {'normalized_symmetry'};
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA_perm( P, indices);

% 2d kernels 
P.curve_err_thres = 0.025; 
P.hist_n_crv = 15; 
P.hist_n_ori = 18; 

P.outputfilename=[outputdatafolder, 'lat5_perm_allcrv.mat'] ;
P.targetfeatures = {'all_curvature'} ;
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA2_perm( P, indices);

P.outputfilename=[outputdatafolder, 'lat5_perm_allori.mat'] ;
P.targetfeatures = {'all_orientation'} ;
P.TSKCCA.No_Prj = 1; 
F_myTSKCCA2_perm( P, indices);
