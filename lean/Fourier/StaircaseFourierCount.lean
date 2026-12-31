import Fourier.StaircaseActiveInset
import Fourier.StaircaseFourierCompiler

/-!
# Registering the exchange with computed lengths as a compiler site

The two secondary lengths are obtained on the selected tag wires.
Their generation and erasure are charged to the secondary stage.
-/
noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open Budget CliffordT Primary Stream

variable {N p m u b x d g v e s keep k w : ℕ}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p ((N+1)^4) m u)
    (S : Stage (room N p b m d u)) (L : Job → Stage (room N p b m d u))
    {P : Machine.Program} {T : Rates} {req : Requests N (room N p b m d u)}
    {A Z : Point N (room N p b m d u)}

theorem request (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (cap : b ≤ N)
    (h : Ordinary S L x g) (le : rate K u 4 ≤ g) (retained : keep ≤ d)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6))
    (run : Region P req p ((N+1)^4) (v*(sizeBits N+p)^e) b m x S
      (cutsAt P req x (v*(sizeBits N+p)^e) K small pos ops
        (equipped L (fun _ => assignment N p b m d u))) A Z k w)
    (rates : T.Covers (localRates (g+3004) (wireRate u (s+108))
      ((g+3004+16)*v) (7+e))) :
    Rect.Request P T N p req (call b m) A Z (room N p b m d u - keep + w) := by
  have more : keep ≤ enlarged N b m d := by
    unfold enlarged
    dsimp only
    omega
  exact .rectangle K small pos ops S (equipped L (fun _ => assignment N p b m d u))
    hx big wide dense cap (by omega) (cost S L _ big wide h) (le.trans (Nat.le_add_right _ _))
    more (tag_bound big wide tag) run rates

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
