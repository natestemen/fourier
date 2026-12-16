import Fourier.FrontierSplit

/-!
# Finite spectators and physical labels

Bounds on spectator sizes use the signed balance across the gap, even
for a spectator whose geometric sector is empty. In particular a finite
sector index does not require a nonemptiness assumption. The two labels
of a tile carry the same unspent table and the same exterior shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry

open Edge DiagramWindow Function
variable {a b : Frontier} {c : Cell} {cs : List Cell} {k r q : ℕ} {g : Geometry}
  (step : SwapAt c a b k)

include step in
theorem Spectator.bound (z : g.Spectator a c cs k) (i : ℕ) (hi : i ≤ a.length) :
    (z.shape i).card ≤ g.left.card + i * ∑ e ∈ a.toFinset, g.capacity e := by
  have cap {j e} (he : a[j]? = some e) :
      g.capacity e ≤ ∑ d ∈ a.toFinset, g.capacity d :=
    Finset.single_le_sum (fun _ _ => Nat.zero_le _) (List.mem_toFinset.mpr (List.mem_of_getElem? he))
  induction i using Nat.strong_induction_on with
  | h i ih =>
    cases i with
    | zero => simp [z.outside.start]
    | succ i =>
      by_cases h₁ : i = k
      · subst i
        rw [z.blank]
        omega
      by_cases h₂ : i = k+1
      · subst i
        have prev := ih k (by omega) (by omega)
        have balance := z.margin.balance
        have hc := cap step.second
        unfold colSize at balance
        rw [show k+2 = k+1+1 from rfl] at balance
        rw [Nat.succ_mul,Nat.succ_mul]
        omega
      have he := List.getElem?_eq_getElem (show i < a.length from hi)
      have prev := ih i (by omega) (by omega)
      have grow := (z.outside.other i _ h₁ h₂ he).growth
      have hc := cap he
      rw [Nat.succ_mul]
      omega

abbrev spectatorFintype (step : SwapAt c a b k) (g : Geometry) (cs : List Cell) :
    Fintype (g.Spectator a c cs k) := by
  let M := ∑ e ∈ a.toFinset, g.capacity e
  let B := g.left.card + a.length * M
  let code (x : g.Spectator a c cs k) (i : Fin (a.length+1)) :
      Σ n : Fin (B+1), Contents.Shape n.val :=
    ⟨⟨(x.shape i.val).card, Nat.lt_succ_of_le ((x.bound step _ (Nat.le_of_lt_succ i.isLt)).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right M (Nat.le_of_lt_succ i.isLt)) _))⟩,
      ⟨x.shape i.val,rfl⟩⟩
  refine Fintype.ofInjective (fun x => (x.bits,code x)) ?_
  intro x y eq
  apply Spectator.ext (congrArg Prod.fst eq)
  funext i
  by_cases hi : i < a.length
  · have hc := congrFun (congrArg Prod.snd eq) (⟨i,by omega⟩ : Fin (a.length+1))
    exact congrArg (fun z : Σ n : Fin (B+1), Contents.Shape n.val => z.2.val) hc
  · rw [x.outside.finish i (by omega), y.outside.finish i (by omega)]


abbrev ActiveSector (g : Geometry) (a : Frontier) (c : Cell) (cs : List Cell) (k : ℕ) :=
  {z : g.Spectator a c cs k // Compatible (orient (g.sign (col c.2)) (z.shape k))
    (orient (g.sign (col c.2)) (z.shape (k+2)))}

abbrev sectorFintype (signs : g.Opposite r q) (ready : Ready r q a (c :: cs))
    (adjacent : Adjacent r c a b) : Fintype ((splits signs ready adjacent).Sector) := by
  letI := spectatorFintype (ready.swapAt adjacent) g cs
  change Fintype (g.ActiveSector a c cs (vertex r c - 1))
  infer_instance


variable (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k)

abbrev physicalTile := signedTile z.property (g.rowSize c z.val.bits)

def before (P : (physicalTile z).Source) : g.Cut a (c :: cs) :=
  (swap step opp fresh).incoming ⟨z,P⟩

def after (Q : (physicalTile z).Target) : g.Cut b cs :=
  (swap step opp fresh).outgoing ⟨z,Q⟩

theorem before_middle (P : (physicalTile z).Source) :
    (before step opp fresh z P).shape (k+1) =
      (signedIncoming z.property (g.rowSize c z.val.bits) P).val := by
  exact update_self _ _ _

theorem after_middle (Q : (physicalTile z).Target) :
    (after step opp fresh z Q).shape (k+1) =
      (signedOutgoing z.property (g.rowSize c z.val.bits) Q).val := by
  exact update_self _ _ _

theorem exterior_shapes (P : (physicalTile z).Source) (Q : (physicalTile z).Target)
    (j : ℕ) (hj : j ≠ k+1) :
    (before step opp fresh z P).shape j = z.val.shape j ∧
    (after step opp fresh z Q).shape j = z.val.shape j := by
  exact ⟨update_of_ne hj _ _,update_of_ne hj _ _⟩

theorem future_hits (P : (physicalTile z).Source) (Q : (physicalTile z).Target) :
    (expose fresh (before step opp fresh z P).bits).2 = z.val.bits ∧
    (after step opp fresh z Q).bits = z.val.bits := by
  let u := bit (z.val.shape k) (signedIncoming z.property (g.rowSize c z.val.bits) P).val
    (g.rowSize c z.val.bits)
  exact ⟨congrArg Prod.snd ((expose fresh).apply_symm_apply (u,z.val.bits)),rfl⟩

/-- The input star is precisely the actual bit read at this table cell. -/
theorem exposed_star (P : (physicalTile z).Source) :
    (before step opp fresh z P).bits ⟨c,List.mem_cons_self⟩ = true ↔
      (nodes z.property).interlaced.star ∈ P.val.val := by
  let h := g.rowSize c z.val.bits
  let K := (signedIncoming z.property h P).val
  have recov := congrArg Prod.fst ((expose fresh).apply_symm_apply
    (bit (z.val.shape k) K h,z.val.bits))
  change (expose fresh ((expose fresh).symm (bit (z.val.shape k) K h,z.val.bits))).1 =
    true ↔ _
  rw [recov]
  change bit (z.val.shape k) K h = true ↔ _
  have star := incoming_star z.property (h := h) P
  have shape : K = orient (g.sign (col c.2)) (incoming z.property h P).val := rfl
  refine Iff.trans ?_ star.symm
  rw [shape]
  simp [bit]

end Fourier.RectangleSchedule.Geometry
