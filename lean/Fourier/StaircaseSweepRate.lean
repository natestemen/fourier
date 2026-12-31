import Fourier.StaircaseSweepPad

/-!
# From letter and cell prices to one rate per public slot

The packet width is controlled both by the precision and by the
square-root register scale. A packet can therefore request every
letter position at once while reusing the lines of one strip.
-/

namespace Fourier.Staircase.Sweep
variable {n b w D H K : ℕ}

theorem width_bits (h : b ≤ n) : width b ≤ sizeBits n := by
  have e := (Nat.div_le_self b M).trans h
  unfold width ranks sizeBits Fourier.Layout.ceilLog
  split
  · next a => rw [Nat.eq_zero_of_le_zero (e.trans (show n ≤ 0 by omega))]; decide
  · rw [Nat.add_sub_cancel]
    by_cases p : b/M = 0
    · rw [p];simp;omega
    have := (Nat.log2_lt p).mpr (lt_of_le_of_lt e Nat.lt_log2_self)
    omega

private theorem logarithm (k : ℕ) : (k+1)*(k+1) ≤ 4*2^k := by
  induction k with
  | zero => decide
  | succ k ih =>
    match k with
    | 0 | 1 => decide
    | j+2 =>
      rw [pow_succ]
      nlinarith only [ih,Nat.zero_le (j*j),Nat.zero_le j]

theorem width_sqrt (hb : M ≤ b) : width b ≤ b.sqrt := by
  have p := Nat.div_pos hb (show 0 < M by decide)
  have l : 2^(b/M).log2 ≤ b/M := le_of_not_gt (fun h =>
    (lt_irrefl _ ((Nat.log2_lt p.ne').mpr h)))
  apply Nat.le_sqrt.mpr
  apply (logarithm (b/M).log2).trans
  rw [Nat.mul_comm]
  exact (Nat.mul_le_mul l (show 4 ≤ M by decide)).trans (Nat.div_mul_le_self _ _)

def Event.price (H K D : ℕ) : Event → ℕ
  | .letter .. => H*K*D^6
  | _ => H*K*D^7

def Job.price (H K D : ℕ) (j : Job) := (j.actions.map (Event.price H K D)).sum

theorem Job.cost {j : Job} (fit : j.Fits w) (h : w ≤ D) :
    j.price H K D ≤ H*K*D^7 := by
  cases j with
  | letters p s i xs =>
    have q : xs.length ≤ D := le_trans fit h
    have eq : (letters p s i xs).price H K D = xs.length * (H*K*D^6) := by
      clear fit q
      induction xs with
      | nil => simp [price,actions]
      | cons x xs ih =>

        simp only [price,actions,List.map_cons,List.sum_cons,List.length_cons,Event.price,
          Nat.succ_mul] at *
        rw [ih]
        omega
    rw [eq]
    exact (Nat.mul_le_mul_right _ q).trans_eq (by ring)
  | _ => simp [price,actions,Event.price]

namespace Layout
variable (A : Layout n b)

theorem event_cost (s : Bool) (h : width b ≤ D) (H K : ℕ) :
    ((A.padded s).map (Job.price H K D)).sum ≤ slotBound b * K * (H*D^7) := by
  have account (xs : List Job) (ok : ∀ j ∈ xs, j.Fits (width b)) :
      (xs.map (Job.price H K D)).sum ≤ xs.length * (H*K*D^7) := by
    induction xs with
    | nil => simp
    | cons j xs ih =>
      rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,Nat.add_comm]
      exact Nat.add_le_add (ih (fun x hx => ok x (List.mem_cons_of_mem _ hx)))
        (Job.cost (ok _ List.mem_cons_self) h)
  apply (account _ (fun _ => A.public_width s)).trans_eq
  rw [A.public_length]
  ring

end Layout
end Fourier.Staircase.Sweep
