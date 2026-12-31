import Fourier.StaircaseSweepTape

/-!
# Exact extension of one whole signed chain

The tape operation acts simultaneously on the entire tableau vector,
including the old words at the two entrances and the strip chains at
the two exits of a packed rectangle.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Word
open CliffordT CliffordT.Synthesis Strip Contents Young Young.StripSeed Peel
open RectangleSchedule RectangleSchedule.Geometry DiagramWindow

variable {h m n k l b r i : ℕ} {s : Orientation} {κ : Shape m} {ν : Shape n}
    {a : FiniteExterior.Plan}

def encode (D : Stock a r) (p : Bits b) (s : Orientation) (h o : ℕ)
    (x : Tableau κ → ℂ) := ∑ T, x T • ket D p s h o T

variable (v : Valid s κ.val ν.val) (len : n = m+k) (o : ℕ) (offset : ν.val.card ≤ o)
    (spare : r < a.K) (fits : o+ν.val.card+r < 2^a.d) (sized : Diagram.count s ν.val ≤ r)
    (p : Bits b) (room : m+l ≤ h) (le : k ≤ l)

include sized le in
theorem extend (K : Routine) (x : Tableau κ → ℂ) :
    let D := Diagram.stock v o offset a spare fits.le
    Tape.ideal a b r spare.le (slots room) (encode D p s h o x) =
      encode D.exhausted p s h o (ColumnInput.extend len v x) := by
  intro D
  unfold encode
  rw [map_sum]
  simp only [map_smul,ColumnInput.extend,Finset.sum_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro T _
  have e : Tape.ideal a b r spare.le (slots room) (ket D p s h o T) =
      ∑ U : Tableau ν, (vector v len T U : ℂ) • ket D.exhausted p s h o U :=
    single v len o offset spare fits sized p room le K T
  rw [e,Finset.smul_sum]
  exact Finset.sum_congr rfl (fun _ _ => by rw [smul_smul,mul_comm])

variable (g : Geometry) (F : ℕ → YoungDiagram)
    (step : Valid (g.sign (.row i)) κ.val ν.val)
    (old : κ.val = F i) (new : ν.val = F (i+1))
    (large : Diagram.count (g.sign (.row i)) ν.val ≤ r)

include len le old new large in
theorem wave (K : Routine) :
    let D := Diagram.stock step o offset a spare fits.le
    Tape.ideal a b r spare.le (slots room)
        (encode D p (g.sign (.row i)) h o (g.rowWave F i (B := κ))) =
      encode D.exhausted p (g.sign (.row i)) h o (g.rowWave F (i+1) (B := ν)) := by
  intro D
  refine (extend step len o offset spare fits large p room le K _).trans ?_
  exact congrArg (encode D.exhausted p (g.sign (.row i)) h o)
    (funext fun U => (rowWave_extend g F i U len step old new).symm)

include len le old new large in
theorem rooted (K : Routine) (z : Root) (low : (F 0).card ≤ m) :
    let D := Diagram.stock step o offset a spare fits.le
    Tape.ideal a b r spare.le (slots room)
        (encode D p (g.sign (.row i)) h o (g.chainAmp F i z (B := κ))) =
      encode D.exhausted p (g.sign (.row i)) h o (g.chainAmp F (i+1) z (B := ν)) := by
  intro D
  refine (extend step len o offset spare fits large p room le K _).trans ?_
  exact congrArg (encode D.exhausted p (g.sign (.row i)) h o)
    (funext fun U => (chain_extend g F i z U len step old new low).symm)

end Fourier.Staircase.Sweep.Word
