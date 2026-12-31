import Fourier.StaircaseStripSlots

/-!
# Boolean program writing the unsorted mass tape

Each output job costs one subtractor and one masked copy of a
coordinate. The long two's-complement charge uses repeated references
to the enable bit. This pass is also run in reverse to erase the tape.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Pack
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Cordic
open Fmm Fmm.Shared FiniteExterior Strip

variable {n d : ℕ}

theorem zero (d : ℕ) : Digit.binary d 0 = fun _ => false := by
  induction d with
  | zero => exact funext fun i => Fin.elim0 i
  | succ d ih =>
    funext j
    cases j using Fin.cases <;> simp [Digit.binary,ih]

def constant (z : Fin n) (c : Bits d) : Job n d :=
  ⟨2,seed .nil z,fun j => if c j then oneRef n else zeroRef n⟩

theorem constant_ok (z : Fin n) (c : Bits d) (x : Bits n) :
    (constant z c).program.answer (constant z c).output x = c := by
  funext j
  simp only [constant,Program.answer]
  split
  · next h => exact (seed_one _ _ x).trans h.symm
  · next h => exact (seed_zero _ _ x).trans (Bool.eq_false_iff.mpr h).symm

variable (a : Plan)

def scratch := 0+5*(plan a).d+(plan a).d

def encode (z : Fin n) (l h v : Word (plan a).d n) (c : ℤ) : Job n (Raw.size (plan a)) :=
  let f := ripple true (.nil : Program n 0) z (plan a).d l h
  let e := Nat.zero_le (0+5*(plan a).d)
  let g := mask f.program f.flag (plan a).d (lift e ∘ v)
  let b := Nat.le_add_right (0+5*(plan a).d) (plan a).d
  let weight := Digit.binary (span (plan a)) (c % 2^span (plan a)).toNat
  ⟨scratch a,g.program,Fin.append g.digits
    (fun j => lift b (if weight j then f.flag else lift e z))⟩

theorem encode_ok (z : Fin n) (l h v : Word (plan a).d n) (c : ℤ) (x : Bits n)
    (hz : x z = false) (L H V : ℕ) (lo : x ∘ l = Stock.raise a.d L)
    (hi : x ∘ h = Stock.raise a.d H) (src : x ∘ v = Stock.raise a.d V)
    (gl : L < 2^a.d) (gh : H < 2^a.d) :
    (encode a z l h v c).program.answer (encode a z l h v c).output x =
      if L < H then Raw.pack (plan a) (V+2^a.d) c else blank (plan a) := by
  let f := ripple true (.nil : Program n 0) z (plan a).d l h
  let e := Nat.zero_le (0+5*(plan a).d)
  let g := mask f.program f.flag (plan a).d (lift e ∘ v)
  let b := Nat.le_add_right (0+5*(plan a).d) (plan a).d
  let weight := Digit.binary (span (plan a)) (c % 2^span (plan a)).toNat
  have keep : Keeps (.nil : Program n 0) f.program := ripple_keeps _ _ _ _ _
  have live : f.program.values x f.flag = decide (L < H) := by
    have step : f.program.values x f.flag =
        decide (Compare.value (x ∘ l) < Compare.value (x ∘ h)) :=
      borrow_lt (.nil : Program n 0) z l h x hz
    erw [lo,hi,Stock.val gl,Stock.val gh] at step
    simpa only [Nat.add_lt_add_iff_right] using step
  change g.program.answer (Fin.append g.digits
    (fun j => lift b (if weight j then f.flag else lift e z))) x = _
  funext j
  cases j using Fin.addCases with
  | left j =>
    have bit : g.program.values x (g.digits j) = (decide (L < H) && Stock.raise a.d V j) := by
      refine (mask_at _ _ _ _ _).trans ?_
      rw [live,Function.comp_apply,keep.use]
      exact congrArg (_ && ·) (congrFun src j)
    by_cases t : L < H
    · rw [if_pos t,Program.answer,Fin.append_left,bit,Raw.pack,Fin.append_left]
      simp [t,Stock.raise,plan,Fmm.Square.starPlan]
    · rw [if_neg t,Program.answer,Fin.append_left,bit,blank,Raw.pack,Fin.append_left,zero]
      simp [t]
  | right j =>
    have e0 : f.program.values x (lift e z) = false := (keep.use e x z).trans hz
    have after : Keeps f.program g.program := mask_keeps _ _ _
    rw [Program.answer,Fin.append_right,after.use]
    by_cases t : L < H
    · rw [if_pos t,Raw.pack,Fin.append_right]
      change f.program.values x _ = weight j
      split
      · next hw => simp [live,t,hw]
      · next hw => simp [e0,hw]
    · rw [if_neg t,blank,Raw.pack,Fin.append_right]
      simp only [Int.zero_emod,Int.toNat_zero,zero]
      split <;> simp [live,e0,t]

variable {a} {r b : ℕ}
def job (a : Plan) (b r j : ℕ) : Job (Record.size b r a.d) (Raw.size (plan a)) :=
  let z := Record.modeWire b r a.d 0
  match field r j with
  | none => constant z (Raw.pack (plan a) 0 (if j = 0 then -1 else 0))
  | some (i,t) => encode a z (Record.lo b r a.d i) (Record.hi b r a.d i)
      (if t then Record.hi b r a.d i else Record.lo b r a.d i) (if t then -1 else 1)

theorem job_fits (a : Plan) (b r j : ℕ) : (job a b r j).size ≤ scratch a := by
  unfold job
  cases field r j
  · change 2 ≤ scratch a
    simp only [scratch,plan,Fmm.Square.starPlan]
    omega
  · exact le_rfl

theorem job_ok (D : Stock a r) (p : Bits b) (s : Orientation) (j : ℕ) :
    (job a b r j).program.answer (job a b r j).output (Record.bits D p s) = payload D j := by
  have hz : Record.bits D p s (Record.modeWire b r a.d 0) = false := Record.at_mode D p s 0
  simp only [job,payload]
  cases field r j with
  | none => exact constant_ok _ _ _
  | some u =>
    obtain ⟨i,t⟩ := u
    cases t
    · exact encode_ok a _ _ _ _ _ _ hz _ _ _ (Record.at_lo D p s i)
        (Record.at_hi D p s i) (Record.at_lo D p s i) (D.lower_lt i) (D.fits.grid i)
    · exact encode_ok a _ _ _ _ _ _ hz _ _ _ (Record.at_lo D p s i)
        (Record.at_hi D p s i) (Record.at_hi D p s i) (D.lower_lt i) (D.fits.grid i)

end Fourier.Staircase.Peel.Pack
