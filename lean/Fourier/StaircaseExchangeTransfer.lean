import Fourier.StaircaseExchangeParity

/-!
# One physical word for both padded pending banks

The two sides are separately padded to the same capacity. This makes
every wire and every gate independent of the actual lengths of the
two real words. The number of suffix columns remains public. Each
column reuses the same pair of check qubits.
-/

namespace Fourier.Staircase.Exchange.Pending
open CliffordT CliffordT.Reversible

variable {n c q : ℕ}

def exchangeBit (i : Fin n) : List (Reversible (size n)) :=
  let a := entry false i
  let b := entry true i
  let h := separated i i
  [.cx a b h,.cx b a h.symm,.cx a b h]

theorem exchangeBit_left (i : Fin n) (w : Bits (size n)) :
    execute (exchangeBit i) w (entry false i) = w (entry true i) := by
  rw [exchangeBit,execute_cons,execute_cons,execute_cons,execute_nil,cx_other _ (separated i i),
    cx_target,cx_other _ (separated i i),cx_target]
  cases w (entry true i) <;> cases w (entry false i) <;> rfl

theorem exchangeBit_right (i : Fin n) (w : Bits (size n)) :
    execute (exchangeBit i) w (entry true i) = w (entry false i) := by
  rw [exchangeBit,execute_cons,execute_cons,execute_cons,execute_nil,cx_target,
    cx_other _ (separated i i).symm,cx_target,cx_target,cx_other _ (separated i i),cx_target]
  cases w (entry true i) <;> cases w (entry false i) <;> rfl

theorem exchangeBit_off (i : Fin n) (w : Bits (size n)) (k : Fin (size n))
    (l : k ≠ entry false i) (r : k ≠ entry true i) :
    execute (exchangeBit i) w k = w k := by
  rw [exchangeBit,execute_cons,execute_cons,execute_cons,execute_nil,cx_other _ r,cx_other _ l,
    cx_other _ r]

def rearrange (xs : List (Fin n)) := xs.flatMap exchangeBit

theorem rearrange_cost (xs : List (Fin n)) :
    bill (rearrange xs) = 3 * xs.length := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [rearrange,List.flatMap_cons,bill_append,← rearrange,ih,List.length_cons,
      Nat.mul_succ,Nat.add_comm]
    rfl

theorem rearrange_entry (xs : List (Fin n)) (nd : xs.Nodup) (w : Bits (size n))
    (i : Fin n) (d : Bool) :
    execute (rearrange xs) w (entry d i) =
      if i ∈ xs then w (entry (!d) i) else w (entry d i) := by
  induction xs generalizing w with
  | nil => simp [rearrange]
  | cons j xs ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    rw [rearrange,List.flatMap_cons,execute_append,← rearrange,ih nd]
    simp only [List.mem_cons]
    by_cases same : i = j
    · subst j
      rw [if_neg fresh,if_pos (Or.inl rfl)]
      cases d
      · exact exchangeBit_left i w
      · exact exchangeBit_right i w
    · have off (b : Bool) : execute (exchangeBit j) w (entry b i) = w (entry b i) := by
        cases b
        · exact exchangeBit_off _ _ _ (mt (entry_inj _ _ _).mp same) (separated i j)
        · exact exchangeBit_off _ _ _ (separated j i).symm (mt (entry_inj _ _ _).mp same)
      simp only [off,same,false_or]

theorem rearrange_tail (xs : List (Fin n)) (w : Bits (size n)) (i : Fin 2) :
    execute (rearrange xs) w (Fin.natAdd (n+n) i) = w (Fin.natAdd (n+n) i) := by
  have disjoint (j : Fin n) (d : Bool) : Fin.natAdd (n+n) i ≠ entry d j := by
    simp only [entry,ne_eq,Fin.ext_iff,Fin.val_natAdd,Fin.val_castAdd]
    omega
  induction xs generalizing w with
  | nil => rfl
  | cons j xs ih =>
    rw [rearrange,List.flatMap_cons,execute_append,← rearrange,ih]
    exact exchangeBit_off _ _ _ (disjoint _ _) (disjoint _ _)

theorem rearrange_pack (a b : Bits n) :
    execute (rearrange (List.finRange n)) (pack a b) = pack b a := by
  funext k
  refine Fin.addCases (fun i => ?_) (fun i => ?_) k
  · refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · change execute _ _ (entry false j) = pack b a (entry false j)
      rw [rearrange_entry _ (List.nodup_finRange _),if_pos (List.mem_finRange _)]
      simp
    · change execute _ _ (entry true j) = pack b a (entry true j)
      rw [rearrange_entry _ (List.nodup_finRange _),if_pos (List.mem_finRange _)]
      simp
  · rw [rearrange_tail];simp [pack]

def transfer (n : ℕ) : Circuit (size n) := lower (rearrange (List.finRange n))

theorem transfer_cost (n : ℕ) : (transfer n).length = 3*n := by
  rw [transfer,← bill_eq_length,rearrange_cost,List.length_finRange]

theorem eval_transfer (u : State (size n)) (a b : Bits n) :
    eval (transfer n) u (pack b a) = u (pack a b) := by
  rw [transfer,← rearrange_pack a b,eval_lower]

def column (c : ℕ) (j : Fin q) : List (Fin (c*q)) :=
  List.ofFn fun i : Fin c => finProdFinEquiv (i,j)

def phase (c : ℕ) (js : List (Fin q)) : Circuit (size (c*q)) :=
  js.flatMap (fun j => signColumn (column c j))

def phaseWeight (a b : Bits (c*q)) (j : Fin q) :=
  tally a (column c j)*tally b (column c j)

theorem phase_cost (c : ℕ) (js : List (Fin q)) :
    (phase c js).length = js.length*(4*c+5) := by
  induction js with
  | nil => exact (Nat.zero_mul _).symm
  | cons j js ih =>
    rw [phase,List.flatMap_cons,List.length_append,cost_signColumn,← phase,ih,List.length_cons,
      Nat.succ_mul js.length,Nat.add_comm (js.length * _)]
    simp [column]

theorem eval_phase (js : List (Fin q)) (u : State (size (c*q))) (a b : Bits (c*q)) :
    eval (phase c js) u (pack a b) =
      (-1:ℂ)^(js.map (phaseWeight a b)).sum * u (pack a b) := by
  induction js generalizing u with
  | nil => simp [phase]
  | cons j js ih =>
    rw [phase,List.flatMap_cons,← phase,eval_append,ih,eval_signColumn,List.map_cons,List.sum_cons,
      Nat.add_comm,pow_add,mul_assoc]; rfl

def word (c q : ℕ) : Circuit (size (c*q)) :=
  phase c (List.finRange q) ++ transfer (c*q)

theorem word_cost (c q : ℕ) : (word c q).length = q*(7*c+5) := by
  rw [word,List.length_append,phase_cost,transfer_cost,List.length_finRange]
  ring

theorem eval_word (u : State (size (c*q))) (a b : Bits (c*q)) :
    eval (word c q) u (pack b a) =
      (-1:ℂ)^(∑ j : Fin q, phaseWeight a b j) * u (pack a b) := by
  rw [word,eval_append,eval_transfer,eval_phase]
  simp [List.finRange,List.map_ofFn,List.sum_ofFn]

end Fourier.Staircase.Exchange.Pending
