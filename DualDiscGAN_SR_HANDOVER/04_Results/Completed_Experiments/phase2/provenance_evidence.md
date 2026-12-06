# Init checkpoint provenance: primary-source evidence

Source repository: github.com/xinntao/ESRGAN, commit `73e9b634cf987f5996ac2dd33f4050922398a921`
(2021-07-28). Quotes are verbatim from that commit.

README.md SHA-256 `716a248def46fceff5221f4d255d90cb7ebcceb42ac4c7d46af0c58353931a9f`.
models/README.md SHA-256 `fdd94bbbf14c19d9f11033e02da6f8d6a8cec81e628766781c265175be4f0f37`.

## Training data of RRDB_PSNR_x4.pth

README.md line 69:
> The **RRDB_PSNR** PSNR_oriented model trained with DF2K dataset (a merged dataset with [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and [Flickr2K](http://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) (proposed in [EDSR](https://github.com/LimBee/NTIRE2017))) is also able to achive high PSNR performance.

models/README.md lines 6 and 8:
> 2. `RRDB_PSNR_x4.pth`: the PSNR-oriented model with **high PSNR performance**.
>
> *Note that* the pretrained models are trained under the `MATLAB bicubic` kernel. 

## How the authors use BSD100, Urban100 and DIV2K val

README.md lines 71 and 76 (benchmark table; the columns are test sets):
> | <sub>Method</sub> | <sub>Training dataset</sub> | <sub>Set5</sub> | <sub>Set14</sub> | <sub>BSD100</sub> | <sub>Urban100</sub> | <sub>Manga109</sub> |
>
> |<sub>RRDB(ours)</sub>| <sub>DF2K</sub>| <sub>**32.73/0.9011**</sub> |<sub>**28.99/0.7917**</sub> |<sub>**27.85/0.7455**</sub> |<sub>**27.03/0.8153**</sub> |<sub>**31.66/0.9196**</sub>|

README.md lines 108-122: the authors publish their SR *results* on BSDS100, urban100 and
"DIV2K (val, test)", i.e. they use these sets as evaluation data.

## What this does and does not establish

- Established by the authors' statement: training set = DF2K = DIV2K + Flickr2K, MATLAB bicubic
  degradation.
- Not established: whether "DIV2K" in DF2K means only the 800 training images. The usual
  convention is DIV2K train (800) + Flickr2K (2650), but the README does not say so. If DIV2K val
  was included, the init's DIV2K-val numbers are optimistic.
- BSD100 / Urban100: the authors report them as benchmark test sets. This is indirect evidence that
  they were held out, not proof.
- Urban100 images were originally collected from Flickr, and Flickr2K is also from Flickr. No
  near-duplicate check between Flickr2K and Urban100 has been done (Flickr2K is about 20 GB and is
  not part of this project).
- Any contamination is the same for every arm, because all arms start from this one frozen
  checkpoint. Between-arm comparisons stay fair; absolute numbers versus other papers carry this
  caveat.
