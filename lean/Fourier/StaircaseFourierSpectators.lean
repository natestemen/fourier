import Fourier.StaircaseActiveExpansion

/-!
# The retained prefix at recursive exchange requests

The logical space is the original input even inside a very small
recursive call. Retained ancestors are part of the physical tape and
can contain quantum data. The child reserves only its own new part of
the tag and its work registers. The root still has to cover the full
physical width, by the definition of Instance.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Stream

variable {N p m u b x d g v e s h keep : ℕ}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p ((N+1)^4) m u)

include K small in
theorem incremental (big : M ≤ b) (wide : b ≤ m)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6)) :
    workspace N p b m d u - keep ≤ records b m*(wireRate u s*(sizeBits N+p)^6) := by
  have lim := space (d := d) (p := p) (u := u) K small (j := 4)
    (r := (N+1)^4) le_rfl big wide
  have hp : 0 < sizeBits N+p := by unfold sizeBits;omega
  apply Nat.sub_le_iff_le_add.mpr
  apply lim.trans
  apply (Nat.add_le_add tag (Nat.mul_le_mul_left _
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hp (show 5 ≤ 6 by decide))))).trans
  exact le_of_eq (by unfold wireRate;ring)

variable (S : Stage (workspace N p b m d u)) (L : Job → Stage (workspace N p b m d u))
    {P : Machine.Program} {req : Requests N (workspace N p b m d u)}
    {A Z : Point N (workspace N p b m d u)}

theorem child_expansion {k w : ℕ} (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (cap : b ≤ N) (positive : 0 < g)
    (cost : Ordinary S L x g) (le : rate K u 4 ≤ g) (_retained : keep ≤ d)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6))
    (run : Region P req p ((N+1)^4) (v*(sizeBits N+p)^e) b m x S
      (cutsAt P req x (v*(sizeBits N+p)^e) K small pos ops L) A Z k w) :
    Expansion P (localRates g (wireRate u s) ((g+16)*v) (7+e)) req p (call b m) A Z
      (workspace N p b m d u - keep + w) := by
  let D := assemble K small pos ops S L
  have all : Timed P req p ((N+1)^4) (v*(sizeBits N+p)^e) A Z (D.tape x) k w :=
    run.compile (f := fun j => (D.tie j).tape x) (fun _ _ _ _ _ h => Cut.compile h)
  have ok := cells K small pos ops S L cost le
  exact Program.expansion_of_pieces hx big wide dense cap positive ok
    (incremental K small big wide tag)
    (all.bounded.trans (generation D hx big wide dense positive ok)) all.runs

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
