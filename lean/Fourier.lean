import Fourier.BandExtraction
import Fourier.Covariance
import Fourier.Observable
import Fourier.Prefix
import Fourier.TagErasure

/-!
Use `Fourier.Young.fourier` and `Fourier.Young.parseval` for the exact
transform. `Fourier.Young.canonical_batched_qft` is the circuit theorem,
conditional on `Fourier.Billed` and `Fourier.Hybrid.BasisProof`.
The representation data in `Fourier.Young.canonical` are constructed
for all sizes, including the empty shape.
-/
