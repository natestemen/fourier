import Fourier.PrimaryResolve
import Fourier.OpenMultiplicity

/-!
# Shared virtual-column cuts suffice

Neither panel has to split the virtual columns into singletons. At
each shared column cut, all old labels seen so far form a prefix. A
stable exchange after the old endpoint preserves these tests. Any
relative permutation between two assignments therefore preserves the
whole old chain, including repeated cuts and empty columns.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Young.Cut.Panel Edge
variable {L R K L' R' : YoungDiagram} {d d' r q : ℕ} {g : Geometry}
  {J : ℕ → ℕ}

def Tests (R : YoungDiagram) (J : ℕ → ℕ) (q : ℕ) (b : Packet.Full L d) : Prop :=
  ∀ i ≤ q, ∃ m ≤ R.card, ∀ t, wire b t < R.card → (wire b t < m ↔ t < J i)

theorem Tests.exchange {b : Packet.Full L d} (h : Tests R J q b)
    (P : Plan (L.card+d)) (lo : R.card ≤ P.a) (lower : ∀ i ≤ q, L.card ≤ J i) :
    Tests R J q (Young.Cut.move P.perm b) := by
  intro i hi
  obtain ⟨m,hm,e⟩ := h i hi
  refine ⟨m,hm,?_⟩
  intro t
  obtain ⟨j,rfl⟩ := image_surjective (Young.Cut.rank P.perm b) t
  rw [wire_motion,plan_early P lo,plan_early P (hm.trans lo),
    image_initial _ (lower i hi)]
  exact e _

namespace Packet

def Shared (u : Packet L R K d) (J : ℕ → ℕ) (q : ℕ) : Prop :=
  ∀ b : u.Support, Tests R J q b.val

theorem Shared.transport {u : Packet L R K d} (h : u.Shared J q)
    (hl : L = L') (hr : R = R') (hd : d = d') :
    (u.transport hl hr hd).Shared J q := by subst L' R' d';exact h

theorem Shared.congr {u : Packet L R K d} (h : u.Shared J q)
    {I : ℕ → ℕ} (eq : ∀ i ≤ q, J i = I i) : u.Shared I q := by
  intro b i hi
  rw [← eq i hi]
  exact h b i hi

private theorem cuts_size {N m n : ℕ} (p : GroupN N) (hm : m ≤ N) (hn : n ≤ N)
    (e : ∀ i : Fin N, (p i).val < m ↔ i.val < n) : m = n := by
  let f : Fin n → Fin m := fun i => ⟨(p (i.castLE hn)).val,(e _).mpr i.isLt⟩
  have inj : Function.Injective f := by
    intro a b h
    have he : p (a.castLE hn) = p (b.castLE hn) := Fin.ext (congrArg (@Fin.val m) h)
    exact Fin.ext (congrArg (@Fin.val N) (p.injective he))
  have onto : Function.Surjective f := by
    intro a
    obtain ⟨i,hi⟩ := p.surjective (a.castLE hm)
    have lt : i.val < n := (e _).mp (by rw [hi];exact a.isLt)
    exact ⟨⟨i.val,lt⟩,Fin.ext (congrArg (@Fin.val N) hi)⟩
  simpa using (Fintype.card_congr (Equiv.ofBijective _ ⟨inj,onto⟩)).symm

theorem Relative.common {b c : Full L d} {p : RelativePerm K R} (hp : Relative K R b c p)
    (size : R.card = K.card + (R.card-K.card)) {i m n : ℕ}
    (hm : m ≤ R.card) (hn : n ≤ R.card)
    (hb : ∀ t, wire b t < R.card → (wire b t < m ↔ t < i))
    (hc : ∀ t, wire c t < R.card → (wire c t < n ↔ t < i))
    (a : Fin (K.card + (R.card-K.card))) : (p a).val < n ↔ a.val < n := by
  have step (t : Fin (K.card + (R.card-K.card))) : (p t).val < m ↔ t.val < n := by
    obtain ⟨j,hj⟩ := image_surjective (Young.Cut.base c) t.val
    have e : wire b j = (p t).val := (congrFun hp.2 j).trans
      ((congrArg (image p) hj).trans (image_at _ t))
    rw [← e,← show wire c j = t.val from hj]
    exact (hb _ (e.trans_lt ((p t).isLt.trans_eq size.symm))).trans
      (hc _ (hj.trans_lt (t.isLt.trans_eq size.symm))).symm
  have same := cuts_size p (hm.trans_eq size) (hn.trans_eq size) step
  rw [← same]
  exact (step _).trans (by rw [same])

end Packet

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q)

theorem data_shared : (data s x).Shared g.rank q := by
  intro b i hi
  exact ⟨(chain x i).card,(mono x hi le_rfl).trans_eq (congrArg YoungDiagram.card (final x)),
    threshold s x hi b.val b.property⟩

theorem relative_shared {b c : g.Pending q 0} (hb : Tests g.right g.rank q b)
    (hc : (data s x).assign c ≠ 0)
    {p : Packet.RelativePerm (chain x 0) g.right} (rel : Packet.Relative (chain x 0) g.right b c p) :
    Stable (runs x).cut q p := by
  constructor
  · intro i hi
    exact rel.1 ⟨i.val,hi⟩
  · intro i hi a
    obtain ⟨m,hm,test⟩ := hb i hi
    exact rel.common (data s x).size hm
      ((mono x hi le_rfl).trans_eq (congrArg YoungDiagram.card (final x))) test
      (threshold s x hi c hc) a

end Inbound
end Fourier.RectangleSchedule.Geometry
