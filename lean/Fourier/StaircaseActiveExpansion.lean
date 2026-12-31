import Fourier.StaircaseActiveCut

/-!
# Large exchange expansion with compiled virtual cuts

The root register includes the retained tag. The only layout estimate
here is the one for that tag. The rest of the register is charged
directly from the dimensions of the concrete open arrays.

A region witness supplies local ordinary fragments and their generation
charges. At a virtual cut it supplies a boundary decomposition, a
secondary region with no further cuts, and the classical machine runs
emitting the three fixed words. These inputs imply the chronological
recursive budget, the error slot bound, and all three local rates.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Stream Contents Secondary
open Young.Cut.Panel (Plan)

variable {N p m u b x d g v e s h : ℕ}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p ((N+1)^4) m u)

abbrev workspace (N p b m d u : ℕ) := width N p ((N+1)^4) b m d u

def wireRate (u s : ℕ) := s + Padding.spaceRate (35988*u) (kernelWire 4)

include K small in
theorem allocation (big : M ≤ b) (wide : b ≤ m)
    (tag : d+1 ≤ records b m*(s*(sizeBits N+p)^6)) :
    workspace N p b m d u ≤ records b m*(wireRate u s*(sizeBits N+p)^6) := by
  have lim := space (d := d) (p := p) (u := u) K small (j := 4)
    (r := (N+1)^4) le_rfl big wide
  have hp : 0 < sizeBits N+p := by unfold sizeBits;omega
  apply lim.trans
  apply (Nat.add_le_add tag (Nat.mul_le_mul_left _
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hp (show 5 ≤ 6 by decide))))).trans
  exact le_of_eq (by unfold wireRate;ring)

variable (S : Stage (workspace N p b m d u)) (L : Job → Stage (workspace N p b m d u))

def assemble : Program Empty (workspace N p b m d u) b m :=
  ⟨S,fun j => hardware K small pos ops (L j)⟩

structure Ordinary (x g : ℕ) : Prop where
  primary : ∃ (n : ℕ) (P : Plan n) (A : Shapes P (blockWidth b) (chunks b)),
    S.events = outerSync b m x A
  price : S.Cells b m (g*(sizeBits N+p)^7)
  secondary : ∀ j ∈ cuts S.events, ∃ (n : ℕ) (P : Plan n) (A : Shapes P (blockWidth b) (chunks b)),
    (L j).events = innerSync b x A
  charge : ∀ j ∈ cuts S.events, (L j).Cells b m (g*(sizeBits N+p)^7)

theorem cells (cost : Ordinary S L x g) (le : rate K u 4 ≤ g) :
    (assemble K small pos ops S L).Cells x (g*(sizeBits N+p)^7) :=
  ⟨cost.primary,cost.price,fun j hj => prices K small pos ops (L j) (j := 4)
    le_rfl le (cost.secondary j hj) (cost.charge j hj)⟩

variable {P : Machine.Program} {req : Requests N (workspace N p b m d u)}
    {A Z : Point N (workspace N p b m d u)}

def cutsAt (P : Machine.Program) (req : Requests N (workspace N p b m d u)) (x h : ℕ)
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p ((N+1)^4) m u) (L : Job → Stage (workspace N p b m d u)) :
    Routine N (workspace N p b m d u) :=
  fun j => Cut P req h x K small pos ops (L j)

theorem expansion {k w : ℕ} (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (cap : b ≤ N) (positive : 0 < g)
    (cost : Ordinary S L x g) (le : rate K u 4 ≤ g)
    (tag : d+1 ≤ records b m*(s*(sizeBits N+p)^6))
    (run : Region P req p ((N+1)^4) (v*(sizeBits N+p)^e) b m x S
      (cutsAt P req x (v*(sizeBits N+p)^e) K small pos ops L) A Z k w) :
    Expansion P (localRates g (wireRate u s) ((g+16)*v) (7+e)) req p (call b m) A Z
      (workspace N p b m d u + w) := by
  let D := assemble K small pos ops S L
  have all : Timed P req p ((N+1)^4) (v*(sizeBits N+p)^e) A Z (D.tape x) k w :=
    run.compile (f := fun j => (D.tie j).tape x) (fun _ _ _ _ _ h => Cut.compile h)
  have ok := cells K small pos ops S L cost le
  exact Program.expansion_of_pieces hx big wide dense cap positive ok
    (allocation K small big wide tag)
    (all.bounded.trans (generation D hx big wide dense positive ok)) all.runs

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
