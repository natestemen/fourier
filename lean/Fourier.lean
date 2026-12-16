import Fourier.Amplification
import Fourier.Batched
import Fourier.Observable

/-!
Partial verification of the batched Young transform. Start with
`Fourier.Young.batched_qft` for the conditional QFT result and
`Fourier.batched_accuracy` for the independent resource theorem.
See `Fourier.Young.Data`, `Fourier.Billed` and `Fourier.Hybrid.BasisProof`
for the main obligations left to a concrete construction.
-/
