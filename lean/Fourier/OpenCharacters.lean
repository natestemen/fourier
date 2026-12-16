import Fourier.OpenThreshold
import Fourier.PanelImage

/-!
# Character of the relative column permutation

Sorting by adjacent descents never crosses a fixed cut of a permutation.
The relative permutation therefore acts by the chosen character on the
whole old column chain. The nontrivial representation action in the
general comparison formula reduces to this scalar on a thin input.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.StripSeed Edge Young.Cut.Panel Equiv Strip
variable {n q i r : ℕ} {g : Geometry} {B : Shape n}

structure Stable (J : ℕ → ℕ) (q : ℕ) (p : GroupN n) : Prop where
  fixed : ∀ a : Fin n, a.val < J 0 → p a = a
  cut : ∀ t ≤ q, ∀ a : Fin n, (p a).val < J t ↔ a.val < J t

namespace Stable
variable {J : ℕ → ℕ} {p : GroupN n} {a b : Fin n}

theorem together (h : Stable J q (p * Equiv.swap a b)) (ab : a.val+1 = b.val)
    (asc : p a < p b) (t : ℕ) (ht : t ≤ q) : a.val < J t ↔ b.val < J t := by
  have l := h.cut t ht a
  have r := h.cut t ht b
  rw [Perm.mul_apply,swap_apply_left] at l
  rw [Perm.mul_apply,swap_apply_right] at r
  omega

theorem earlier (h : Stable J q (p * Equiv.swap a b)) (ab : a.val+1 = b.val)
    (asc : p a < p b) : J 0 ≤ a.val := by
  by_contra! lo
  have l := h.fixed a lo
  have r := h.fixed b ((h.together ab asc 0 (Nat.zero_le _)).mp lo)
  rw [Perm.mul_apply,swap_apply_left] at l
  rw [Perm.mul_apply,swap_apply_right] at r
  omega

theorem unswap (h : Stable J q (p * Equiv.swap a b)) (ab : a.val+1 = b.val)
    (asc : p a < p b) : Stable J q p := by
  have lo := h.earlier ab asc
  constructor
  · intro c hc
    have e := h.fixed c hc
    rwa [Perm.mul_apply,swap_apply_of_ne_of_ne (by omega) (by omega)] at e
  · intro t ht c
    have e := h.cut t ht (Equiv.swap a b c)
    rw [Perm.mul_apply,← Perm.mul_apply (Equiv.swap a b),swap_mul_self,Perm.one_apply] at e
    have eq := h.together ab asc t ht
    rw [e,swap_apply_def]
    split_ifs <;> first | rfl | subst c;tauto

private theorem locate {t : ℕ} (lo : J 0 ≤ t) (hi : t < J q) :
    ∃ i < q, J i ≤ t ∧ t < J (i+1) := by
  induction q with
  | zero => omega
  | succ q ih =>
    by_cases e : t < J q
    · obtain ⟨i,h,l,r⟩ := ih e
      exact ⟨i,by omega,l,r⟩
    · exact ⟨q,by omega,by omega,hi⟩

theorem eigen (top : J q = n) (d : Orientation) (w : Tableau B → ℂ)
    (localAct : ∀ t < q, ∀ a b : Fin n, J t ≤ a.val → a.val+1 = b.val → b.val < J (t+1) →
      acts B (Equiv.swap a b) w = (d.phase : ℂ) • w) (hp : Stable J q p) :
    acts B p w = (d.character p : ℂ) • w := by
  induction p using PermLift.induction_ascent with
  | one =>
    funext T
    cases d <;> simp [acts,(representation _).one,Matrix.one_apply,
      Orientation.character,apply_ite Complex.ofReal,ite_mul]
  | step p a b ab asc ih =>
    obtain ⟨t,ht,lo,hi⟩ := locate (hp.earlier ab asc) (q := q) (a.isLt.trans_eq top.symm)
    have localEq := localAct t ht a b lo ab
      ((hp.together ab asc _ ht).mp hi)
    have scale (c : ℂ) : acts B p (c • w) = c • acts B p w := by
      funext Y
      simp only [acts,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_left_comm c]
    have phase : d.character (p * Equiv.swap a b) = d.phase * d.character p := by
      cases d <;> simp [Orientation.character,Orientation.phase,Perm.sign_swap (show a ≠ b by omega)]
    rw [acts_mul,localEq,scale,ih (hp.unswap ab asc),smul_smul,phase,Complex.ofReal_mul]
end Stable


namespace Packet
open UnitGrid
variable {L R K : YoungDiagram} {d : ℕ}

def Signed (u : Packet L R K d) (s : Orientation) : Prop :=
  ∀ p : RelativePerm K R, Young.Cut.Tail _ _ p →
  (∀ i m, L.card ≤ i → i ≤ L.card+d → m ≤ R.card → u.CutAt i m →
    ∀ t < R.card, image p t < m ↔ t < m) →
  ∀ Q, u.transfer Q p = (s.character p : ℂ) • u.col Q

variable (u w : Packet L R K d) (s : Orientation) (Q : Fill K)

/-- Pure matching coefficient. The relative permutation is determined
pointwise by the two assignments and its only contribution is parity. -/
def phaseAt (K R : YoungDiagram) (s : Orientation) (b c : Full L d) : ℂ :=
  if rel : ∃ p, Relative K R b c p then s.character rel.choose else 0

def matching := ∑ b, conj (u.assign b) * ∑ c, w.assign c * phaseAt K R s b c

def columnProduct := ∑ S, conj (u.col Q S) * w.col Q S

def separated := u.rowProduct Q w * u.columnProduct w Q * u.matching w s

theorem link_signed (dense : u.Dense) (signed : w.Signed s) {b c : Full L d}
    (hb : u.assign b ≠ 0) (hc : w.assign c ≠ 0) :
    u.link Q w b c = u.columnProduct w Q * phaseAt K R s b c := by
  unfold link phaseAt
  split
  · rename_i hp
    have he := signed hp.choose hp.choose_spec.1
      (fun _ _ lo hi hn cut => hp.choose_spec.cuts hb hc dense lo hi hn cut) Q
    rw [colProduct,he,columnProduct,Finset.sum_mul]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [Pi.smul_apply,smul_eq_mul];ring
  · simp

theorem direct_signed (dense : u.Dense) (signed : w.Signed s) :
    u.direct Q w = u.separated w s Q := by
  rw [direct,separated,matching]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ => ?_
  by_cases hb : u.assign b = 0
  · simp [hb]
  by_cases hc : w.assign c = 0
  · simp [hc]
  rw [link_signed _ _ s Q dense signed hb hc]
  ring

end Packet
namespace Inbound
open Packet UnitGrid Young.SignedInduction

variable (s : g.Opposite r q) (x : g.OpenInput r q) (d : Orientation)

private theorem old_local (Q : Fill (chain x 0)) (t : ℕ) (ht : t < q) (a b : Fin g.right.card)
    (lo : (chain x t).card ≤ a.val) (adj : a.val+1 = b.val)
    (hi : b.val < (chain x (t+1)).card) :
    acts (⟨g.right,rfl⟩ : Shape g.right.card) (Equiv.swap a b) (columnState x Q) =
      ((g.sign (col t)).phase : ℂ) • columnState x Q := by
  let n := (chain x t).card
  let h := old x t
  have len : (chain x (t+1)).card = n+h := advance x ht
  have fit : n+h ≤ g.right.card :=
    len.ge.trans ((mono x ht le_rfl).trans_eq (congrArg YoungDiagram.card (final x)))
  let u : Fin h := ⟨a.val-n,by dsimp [n] at *;omega⟩
  let v : Fin h := ⟨b.val-n,by dsimp [n] at *;omega⟩
  have ne : u ≠ v := by simp only [ne_eq,Fin.ext_iff,u,v,n];omega
  have ea : (band n _ h fit).slot u = a := Fin.ext (Nat.add_sub_of_le lo)
  have eb : (band n _ h fit).slot v = b := Fin.ext (Nat.add_sub_of_le (show n ≤ b.val by
    unfold n;omega))
  have he := chain_action (g := g.byColumn) (F := chain x)
    (B := ⟨g.right,rfl⟩) (singleRoot Q) (fun _ hi => valid x hi) (final x).symm
    ht len fit (Equiv.swap u v)
  have phase : (g.byColumn.sign (row t)).character (Equiv.swap u v) = (g.sign (col t)).phase := by
    change (g.sign (col t)).character _ = _
    cases (g.sign (col t)) <;> simp [Orientation.character,Orientation.phase,Perm.sign_swap ne]
  rw [Interval.embed_swap,phase] at he
  change acts _ (Equiv.swap ((band n _ h fit).slot u) ((band n _ h fit).slot v)) _ = _ at he
  rw [ea,eb] at he
  exact he


private theorem recast_character {m : ℕ} (e : m = n) (p : GroupN m) :
    d.character (Stream.recast e p) = d.character p := by subst n;rfl

theorem data_signed (signs : ∀ i < q, g.sign (col i) = d) : (data s x).Signed d := by
  intro p tail cuts Q
  let v := Stream.recast (data s x).size.symm p
  have hi : UnitGrid.image v = UnitGrid.image p := funext fun i => image_recast _ _ _
  have st : Stable (fun i => (chain x i).card) q v := by
    constructor
    · intro a ha
      have e := congrFun hi a.val
      rw [image_at] at e
      apply Fin.ext
      let b : Fin (chain x 0).card := ⟨a.val,ha⟩
      exact e.trans ((image_at p (b.castAdd _)).trans (congrArg Fin.val (tail b)))
    · intro t ht a
      have lo : g.left.card ≤ g.rank t := g.rank_mono (Nat.zero_le _)
      have up : g.rank t ≤ g.left.card + g.rest q 0 :=
        (g.rank_mono ht).trans_eq (g.rank_rest (Nat.zero_le q))
      have bound := (mono x ht le_rfl).trans_eq (congrArg YoungDiagram.card (final x))
      have h := cuts (g.rank t) _ lo up bound (threshold s x ht) _ a.isLt
      rw [← hi,image_at] at h
      exact h
  have eq := st.eigen (B := ⟨g.right,rfl⟩) (congrArg YoungDiagram.card (final x)) d
    (columnState x Q) (by
      intro t ht a b lo adj up
      rw [← signs t ht];exact old_local x Q t ht a b lo adj up)
  have e : d.character v = d.character p := recast_character _ _ _
  rw [e] at eq
  exact eq

end Inbound
end Fourier.RectangleSchedule.Geometry
