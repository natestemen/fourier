import Fourier.StaircaseExchangePlaced

/-!
# Composition of a virtual tie on physical wires

The first array runs backwards. The active circuit changes amplitudes
with the input hits still present. The exact pending word then moves
and signs those hits, leaving all other wires untouched. The final
array runs forwards. The local checks on the two arrays are on their
individual cells, with common words for all values of the controls.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Array
open CliffordT

variable {ι κ η : Type} [Fintype ι] [Fintype κ] [Fintype η]
    {E : ι → Type} {F : κ → Type}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℂ (E i)]
    [∀ i, NormedAddCommGroup (F i)] [∀ i, NormedSpace ℂ (F i)]
    {n c q : ℕ} {R : Control E n} {S : Control F n}

def sandwich (front back : Slot → Circuit n) (active : Circuit n)
    (p : Pending.Packet η n c q) : Circuit n :=
  reverse (emit front (order c q)) ++ active ++ p.circuit ++ emit back (order c q)

variable {front back : Slot → Circuit n} {active : Circuit n} (p : Pending.Packet η n c q)

omit [Fintype η] in
theorem sandwich_cost {K : ℕ}
    (l : ∀ i ∈ order c q, (front i).length ≤ K)
    (r : ∀ i ∈ order c q, (back i).length ≤ K) :
    (sandwich front back active p).length ≤ 4*c*q*K + active.length + q*(7*c+5) := by
  rw [sandwich,List.length_append,List.length_append,List.length_append,p.gates]
  apply (Nat.add_le_add (Nat.add_le_add_right (Nat.add_le_add_right (program_cost l).2 _) _)
    (program_cost r).1).trans
  exact le_of_eq (by ring)

private theorem compose {a b : Circuit n} {u v w : State n} {x y : ℝ}
    (l : ‖eval a u - v‖ ≤ x) (r : ‖eval b v - w‖ ≤ y) :
    ‖eval (a++b) u - w‖ ≤ x+y := by
  rw [eval_append]
  apply (norm_sub_le_norm_sub_add_norm_sub _ (eval b v) _).trans
  rw [← map_sub,LinearIsometryEquiv.norm_map]
  exact add_le_add l r

theorem sandwich_error (L : Panel R c q) (T : Panel S c q)
    {δ ε : ℝ} (pos : 0 ≤ δ)
    (u : L.Ends) (v : T.Ends) (x : L.Target) (y : T.Source)
    (l : R.Checks front (order c q) δ) (r : S.Checks back (order c q) δ)
    (exchange : ‖eval active (R.pack (L.beginAt u (L.backward x))) - p.before‖ ≤
      ε*‖R.pack (L.beginAt u (L.backward x))‖)
    (transport : p.after = S.pack (T.beginAt v y)) :
    ‖eval (sandwich front back active p) (R.pack (L.endAt u x)) -
      S.pack (T.endAt v (T.forward y))‖ ≤
        (((2*c*q : ℕ):ℝ)*δ*(2+ε)+ε)*‖R.pack (L.endAt u x)‖ := by
  have h := l.unit (L.beginAt u (L.backward x))
  rw [L.action_symm] at h
  have initial := L.read_error l pos u x
  have endBound := T.emit_error r pos v y
  rw [← h] at exchange
  have exactHits : ‖eval p.circuit p.before - S.pack (T.beginAt v y)‖ ≤ 0 := by
    rw [p.exact,transport,sub_self,norm_zero]
  have size : ‖S.pack (T.beginAt v y)‖ ≤ (1+ε)*‖R.pack (L.endAt u x)‖ := by
    rw [← transport,p.norm]
    apply (norm_le_norm_sub_add _ (eval active (R.pack (L.beginAt u (L.backward x))))).trans
    rw [norm_sub_rev,LinearIsometryEquiv.norm_map,← h]
    exact (add_le_add_left exchange _).trans_eq (by ring)
  have last := endBound.trans (mul_le_mul_of_nonneg_left size (by positivity))
  exact (compose (compose (compose initial exchange) exactHits) last).trans_eq (by ring)

end Fourier.Staircase.Exchange.Array
