import Fourier.BooleanSegment

/-!
# A compiled many-to-many lookup

Recursing on the public comparison list implements
compare/exchange, bounded-width segmented accumulation, then inverse
exchange on just the answers. The comparison bits are the actual
saved borrows from the forward run. All reads are at public addresses.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Frame
open Comparator Compare
variable {n k w d b : ℕ}

def resolveEnd (m w d b : ℕ) : Comparator.Net → ℕ → ℕ
  | [],k => scanEnd k d b m
  | _::s,k => muxEnd (resolveEnd m w d b s (next k w (d+1))) b

theorem resolve_size (m w d b : ℕ) (s : Net) (k : ℕ) :
    resolveEnd m w d b s k =
      k + m*(5*d+8*b) + s.length*(5*(d+1)+6*w+6*b) := by
  induction s generalizing k with
  | nil => simp [resolveEnd,scan_size]
  | cons g s ih => rw [resolveEnd,muxEnd,ih,next,muxEnd,List.length_cons]; ring

theorem resolve_ge (m w d b : ℕ) (s : Net) (k : ℕ) : k ≤ resolveEnd m w d b s k := by
  rw [resolve_size]; omega

variable (head : Fin (d+1) → Fin w) (data : Fin b → Fin w)

def primary := key (head ∘ Fin.succ)
def requested (x : Bits w) := x (head 0)

theorem packed : Comparator.rank (primary head) (requested head) = key head := by
  funext x
  unfold Comparator.rank primary requested key
  rw [value_first]
  simp only [Function.comp_apply,Function.comp_assoc,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat]
  ring

theorem primary_order {v : ℕ → Bits w} {m : ℕ} (ord : Ordered (key head) id v m) :
    Ordered (primary head) id v m := by
  rw [←packed] at ord
  intro i j hij hj
  have h := ord i j hij hj
  unfold Comparator.rank at h
  cases a : requested head (v (id i)) <;> cases e : requested head (v (id j)) <;>
    simp only [a,e,Bool.toNat_false,Bool.toNat_true] at h <;> omega

def resolve (m : ℕ) : (s : Net) → {k : ℕ} → Frame n k w → Fin (n+k) →
    Frame n (resolveEnd m w d b s k) b
  | [],_,f,z => f.totals (head ∘ Fin.succ) data z m
  | g::s,k,f,z =>
    let r := f.compareSwap head g z
    let t := resolve m s r (lift (next_ge k w (d+1)) z)
    t.mux g.1 g.2 (lift (resolve_ge m w d b s (next k w (d+1))) (f.control head g z))

variable (m : ℕ) (s : Net) (f : Frame n k w) (z : Fin (n+k))

theorem resolve_keeps : Keeps f.tape (resolve head data m s f z).tape := by
  induction s generalizing k with
  | nil => exact f.totals_keeps _ _ _ _
  | cons g s ih =>
    rw [resolve]
    let r := f.compareSwap head g z
    let y := lift (next_ge k w (d+1)) z
    let t := resolve head data m s r y
    let e := resolve_ge m w d b s (next k w (d+1))
    exact (f.compare_keeps head g z).trans
      ((ih r y).trans (t.mux_keeps g.1 g.2 (lift e (f.control head g z))) e) (next_ge _ _ _)

theorem resolve_action (x : Bits n) (hz : f.tape.values x z = false)
    (ord : Ordered (key head) id (run (key head) s (f.bits x)) m)
    (i : ℕ) (hi : (route (key head) s (f.bits x)).symm i < m) :
    (resolve head data m s f z).number x i ≡
      (accum (primary head) (payload data) (run (key head) s (f.bits x))
        ((route (key head) s (f.bits x)).symm i+1)).2 [MOD 2^b] := by
  induction s generalizing k i with
  | nil => exact f.totals_correct _ data z x hz (primary_order head ord) hi
  | cons g s ih =>
    let r := f.compareSwap head g z
    let y := lift (next_ge k w (d+1)) z
    let t := resolve head data m s r y
    let e := resolve_ge m w d b s (next k w (d+1))
    let a := lift e (f.control head g z)
    have hy : r.tape.values x y = false := ((f.compare_keeps head g z).use _ x z).trans hz
    have hr : r.bits x = step (key head) g (f.bits x) := f.compare_bits head g z x hz
    have ha : t.tape.values x a = switch (key head) g (f.bits x) :=
      ((resolve_keeps head data m s r y).use e x _).trans (f.control_bit head g z x hz)
    let p := toggle g.1 g.2 (switch (key head) g (f.bits x))
    have eq : route (key head) (g::s) (f.bits x) = (route (key head) s (r.bits x)).trans p :=
      by rw [hr]; rfl
    rw [run,←hr] at ord
    rw [eq,Equiv.symm_trans_apply,show p.symm = p from toggle_symm _ _ _] at hi
    rw [run,←hr,eq,Equiv.symm_trans_apply,show p.symm = p from toggle_symm _ _ _]
    change value ((t.mux g.1 g.2 a).bits x i) ≡ _ [MOD 2^b]
    rw [mux_bits,ha]
    exact ih r y hy ord (p i) hi

/-- Original-address associative semantics. A record with low header
bit set is a request. All such records must supply a zero summand. -/
theorem resolve_correct (x : Bits n) (hz : f.tape.values x z = false)
    (sup : Supported id m s)
    (ord : Ordered (key head) id (run (key head) s (f.bits x)) m)
    (zero : ∀ i < m, requested head (f.bits x i) = true → payload data (f.bits x i) = 0)
    {i : ℕ} (hi : i < m) (req : requested head (f.bits x i) = true) :
    (resolve head data m s f z).number x i ≡
      ∑ j : Fin m, if primary head (f.bits x j) = primary head (f.bits x i)
        then payload data (f.bits x j) else 0 [MOD 2^b] := by
  have h : (route (key head) s (f.bits x)).symm i < m :=
    (route_lt_iff (key head) (f.bits x) sup _).mp (by simpa)
  have eq := gathered (primary head) (requested head) (payload data) (f.bits x) sup
    (by rw [packed]; exact ord) zero hi req
  unfold gather at eq
  rw [packed] at eq
  rw [←eq]
  exact resolve_action head data m s f z x hz ord i h

end Fourier.CliffordT.Boolean.Arithmetic.Frame
