import Fourier.StaircaseActiveCharged

/-!
# Incremental exchange rates with both active-length counters

The unaugmented primary and secondary stages supply their local prices.
The secondary stages are then equipped with the physical controls.
The register is wide enough for the two original lengths, subtraction
tape and clean outputs on top of the retained ancestor prefix.
The region witness must still verify the actual layout and execution
of those stages, including their generation time.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open Budget CliffordT Primary Stream

variable {N p m u b x d g v e s keep : ℕ}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p ((N+1)^4) m u)
    (S : Stage (room N p b m d u)) (L : Job → Stage (room N p b m d u))
    (ρ : Job → LayoutAt N p b m d u)

def equipped : Job → Stage (room N p b m d u) := fun j => charge (tap (ρ j)) (L j)

theorem cost (big : M ≤ b) (wide : b ≤ m) (h : Ordinary S L x g) :
    Ordinary S (equipped L ρ) x (g+3004) :=
  ⟨h.primary,increase S h.price,h.secondary,
    fun j hj => charged big wide (ρ j) (L j) (h.charge j hj)⟩

variable {P : Machine.Program} {req : Requests N (room N p b m d u)}
    {A Z : Point N (room N p b m d u)}

theorem child {k w : ℕ} (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (cap : b ≤ N)
    (h : Ordinary S L x g) (le : rate K u 4 ≤ g) (retained : keep ≤ d)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6))
    (run : Region P req p ((N+1)^4) (v*(sizeBits N+p)^e) b m x S
      (cutsAt P req x (v*(sizeBits N+p)^e) K small pos ops (equipped L ρ)) A Z k w) :
    Expansion P (localRates (g+3004) (wireRate u (s+108)) ((g+3004+16)*v) (7+e))
      req p (call b m) A Z (room N p b m d u - keep + w) := by
  have more : keep ≤ enlarged N b m d := by
    unfold enlarged
    dsimp only
    omega
  exact child_expansion K small pos ops S (equipped L ρ)
    hx big wide dense cap (by omega) (cost S L ρ big wide h)
    (le.trans (Nat.le_add_right _ _)) more (tag_bound big wide tag) run

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
