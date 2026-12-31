import Fourier.StaircaseCauchyEarlier

/-!
# One-bit parity scan with saved inverse switches

The comparison network orders records by coordinate and request
bit. The accumulator uses an empty segmentation key, so its low
bit is the parity through the current sorted record. Each switch
is then replayed on just that low bit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Scan
open Comparator
variable {n k w d : ℕ}

def endAt (m w d : ℕ) : Net → ℕ → ℕ
  | [],k => Frame.scanEnd k 0 1 m
  | _::s,k => Frame.muxEnd (endAt m w d s (Frame.next k w (d+1))) 1

theorem size (m w d : ℕ) (s : Net) (k : ℕ) :
    endAt m w d s k = k + 8*m + s.length*(5*(d+1)+6*w+6) := by
  induction s generalizing k with
  | nil => rw [endAt,Frame.scan_size,List.length_nil]; ring
  | cons g s ih => rw [endAt,Frame.muxEnd,ih,Frame.next,Frame.muxEnd,List.length_cons]; ring

theorem ge (m w d : ℕ) (s : Net) (k : ℕ) : k ≤ endAt m w d s k := by rw [size]; omega

variable (head : Fin (d+1) → Fin w) (data : Fin 1 → Fin w) (m : ℕ)

def collect : (s : Net) → {k : ℕ} → Arithmetic.Frame n k w → Fin (n+k) →
    Arithmetic.Frame n (endAt m w d s k) 1
  | [],_,f,z => f.totals (d := 0) Fin.elim0 data z m
  | g::s,k,f,z =>
    let y := f.compareSwap head g z
    let p := collect s y (lift (Frame.next_ge k w (d+1)) z)
    p.mux g.1 g.2 (lift (ge m w d s (Frame.next k w (d+1))) (f.control head g z))

variable (s : Net) (f : Arithmetic.Frame n k w) (z : Fin (n+k))

theorem kept : Keeps f.tape (collect head data m s f z).tape := by
  induction s generalizing k with
  | nil => exact f.totals_keeps _ _ _ _
  | cons g s ih =>
    rw [collect]
    exact (f.compare_keeps head g z).trans
      ((ih _ _).trans (Frame.mux_keeps _ _ _ _) (ge _ _ _ _ _)) (Frame.next_ge _ _ _)

theorem through (x : Bits n) (hz : f.tape.values x z = false)
    (j : ℕ) (fit : (route (Frame.key head) s (f.bits x)).symm j < m) :
    (collect head data m s f z).number x j ≡
      (accum (fun _ => 0) (Frame.payload data) (run (Frame.key head) s (f.bits x))
        ((route (Frame.key head) s (f.bits x)).symm j + 1)).2 [MOD 2] := by
  induction s generalizing k j with
  | nil =>
    have e : Frame.key (w := w) (d := 0) Fin.elim0 = fun _ => 0 := by
      funext _
      simp [Frame.key,Compare.value]
    have ord : Ordered (Frame.key (w := w) (d := 0) Fin.elim0) id (f.bits x) m := by
      rw [e]
      exact fun _ _ _ _ => le_rfl
    have h := f.totals_correct (d := 0) Fin.elim0 data z x hz ord (i := j) fit
    rw [e] at h
    exact h
  | cons g s ih =>
    let y := f.compareSwap head g z
    let l := Frame.next_ge k w (d+1)
    let u := lift l z
    let r := collect head data m s y u
    let e := ge m w d s (Frame.next k w (d+1))
    let gate := lift e (f.control head g z)
    let swap := Frame.toggle g.1 g.2 (switch (Frame.key head) g (f.bits x))
    have hu : y.tape.values x u = false := ((f.compare_keeps head g z).use l x z).trans hz
    have step' : y.bits x = step (Frame.key head) g (f.bits x) := f.compare_bits _ _ _ x hz
    have saved : r.tape.values x gate = switch (Frame.key head) g (f.bits x) :=
      ((kept head data m s y u).use e x _).trans (f.control_bit head g z x hz)
    have eq : route (Frame.key head) (g::s) (f.bits x) =
        (route (Frame.key head) s (y.bits x)).trans swap := by rw [step']; rfl
    have back : swap.symm = swap := Frame.toggle_symm _ _ _
    rw [eq,Equiv.symm_trans_apply,back] at fit
    rw [run,← step',eq,Equiv.symm_trans_apply,back]
    change Compare.value ((r.mux g.1 g.2 gate).bits x j) ≡ _ [MOD 2]
    rw [Frame.mux_bits,saved]
    exact ih y u hu (swap j) fit

end Scan
end Cuts
end Fourier.Staircase.Cauchy
