import Fourier.SingletonCarrierColumns

/-!
# Unprocessed column names commute with earlier cells

A column action outside the processed prefix is a permutation of live
matching endpoints. A legal relabeling at the old cut lifts to the new
cut with exactly the same shape string. This construction includes flat
steps and superpositions with a hit in a different column of the band.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Strip Function Young

variable {n k : ℕ} {s : Orientation} {a b : Frontier}
    {cs : List Cell} {c : Cell} {p : GroupN n}

def Names (p : GroupN n) (T U : BitTable cs) : Prop :=
  ∀ i t, booked T (i,t) = booked U (i,image p t)

structure Named (p : GroupN n) (X Y : (grid s).Cut a cs) : Prop where
  path : X.shape = Y.shape
  names : Names p X.bits Y.bits

namespace Names

theorem inv {T U : BitTable cs} (h : Names p T U) : Names p⁻¹ U T := by
  intro i t
  have e : image p (image p⁻¹ t) = t := (renameRows p).apply_symm_apply _
  rw [h i (image p⁻¹ t),e]

theorem unique {T U V : BitTable cs} (h : Names p T U) (l : Names p V U) : T = V := by
  apply bit_eq
  intro i t
  rw [h i t,l i t]

theorem fixed {T U : BitTable cs} (h : Names p T U) (fix : image p c.2 = c.2) :
    booked T c = booked U c := by
  simpa only [fix] using h c.1 c.2

theorem tail (fresh : c ∉ cs) (fix : image p c.2 = c.2)
    {T U : BitTable (c::cs)} (h : Names p T U) :
    Names p (expose fresh T).2 (expose fresh U).2 := by
  intro i t
  by_cases e : (i,t) = c
  · have he : (i,image p t) = c :=
      Prod.ext (show i = c.1 from congrArg Prod.fst e)
        ((congrArg (image p) (congrArg Prod.snd e)).trans fix)
    simp [e,he,booked,fresh]
  · have ne : (i,image p t) ≠ c := by
      intro f
      exact e (Prod.ext (show i = c.1 from congrArg Prod.fst f)
        ((renameRows p).injective ((congrArg Prod.snd f).trans fix.symm)))
    rw [BandKernel.booked_rest fresh T _ e,BandKernel.booked_rest fresh U _ ne,h]

end Names

namespace Named

variable {X Y : (grid s).Cut a (c::cs)} {W Z : (grid s).Cut b cs}

theorem unique {x y z : (grid s).Cut a cs} (h : Named p x z) (l : Named p y z) :
    x = y := Cut.ext (h.names.unique l.names) (h.path.trans l.path.symm)

theorem inv {x y : (grid s).Cut a cs} (h : Named p x y) :
    Named p⁻¹ y x := ⟨h.path.symm,h.names.inv⟩

theorem equiv (h : ∀ x : (grid s).Cut a cs, ∃ y, Named p x y) :
    ∃ e : Equiv.Perm ((grid s).Cut a cs), ∀ x, Named p x (e x) := by
  choose f hf using h
  have inj : Injective f := by
    intro x y e
    exact (hf x).unique (e.symm ▸ hf y)
  exact ⟨Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,rfl⟩),hf⟩

variable {fresh : c ∉ cs}

theorem step (h : Named p X Y) (f : Named p W Z) (fix : image p c.2 = c.2)
    (u : BandKernel.Step fresh k X W) : BandKernel.Step fresh k Y Z := by
  have tail := h.names.tail fresh fix
  rw [u.tail] at tail
  exact ⟨tail.inv.unique f.names.inv,fun i ne => (congrFun h.path.symm i).trans
    ((u.rest _ ne).trans (congrFun f.path i))⟩

theorem step_iff (fresh : c ∉ cs) (h : Named p X Y) (f : Named p W Z)
    (fix : image p c.2 = c.2) :
    BandKernel.Step fresh k X W ↔ BandKernel.Step fresh k Y Z := by
  have hfix : image p⁻¹ c.2 = c.2 :=
    (renameRows p).symm_apply_eq.mpr fix.symm
  exact ⟨h.step f fix,h.inv.step f.inv hfix⟩

theorem face (h : Named p X Y) (f : Named p W Z) (fix : image p c.2 = c.2) :
    faceEntry n X W c = faceEntry n Y Z c := by
  simp only [faceEntry,Geometry.face,width,h.path,f.path,h.names.fixed fix]

theorem entry (av : Ready n n a (c::cs)) (adj : Adjacent n c a b) (h : Named p X Y)
    (f : Named p W Z) (fix : image p c.2 = c.2) :
    (splits (signs s n) av adj).layer (Pi.single X 1) W =
    (splits (signs s n) av adj).layer (Pi.single Y 1) Z := by
  have e (x : (grid s).Cut a (c::cs)) (w : (grid s).Cut b cs) :
      (splits (signs s n) av adj).layer (Pi.single x 1) w = kernel n [c] (ds := cs) x w :=
    BandKernel.arbitrary_entry (av.swapAt adj) (signs s n _ av.fresh.1 _ av.fresh.2.1)
      av.fresh.2.2 (Nat.sub_add_cancel adj.positions.1) x w
  have hk := Nat.sub_add_cancel adj.positions.1
  rw [e,e,BandKernel.one_kernel av.fresh.2.2 hk,BandKernel.one_kernel av.fresh.2.2 hk,
    h.step_iff av.fresh.2.2 f fix,h.face f fix]

theorem lift (sw : SwapAt c a b k) (h : Named p X Y) (fix : image p c.2 = c.2)
    (old : BandKernel.Step fresh k X W) : ∃ Z, Named p W Z := by
  let T := (expose fresh Y.bits).2
  have out : (grid s).Outside b k T W.shape := by
    have hw := (outside_frontier sw).mp ((outside_bits sw fresh _).mp (Y.outside k))
    have ee : update (update Y.shape (k+1) (W.shape (k+1))) (k+1) (W.shape (k+1)) = W.shape := by
      funext i
      by_cases e : i = k+1
      · subst i; simp
      · rw [update_of_ne e,update_of_ne e,← h.path,old.rest _ e]
    rw [update_idem] at ee
    have : k+1 < b.length := sw.length ▸ sw.inside
    exact ee ▸ hw.update this (W.shape (k+1))
  have facts := (input_iff (g := grid s) rfl fresh _ _ _ _).mp
    ⟨Y.link _ _ sw.first,Y.link _ _ sw.second⟩
  have news := (output_iff (g := grid s) rfl _ _ _ _).mp
    ⟨W.link _ _ sw.newFirst,W.link _ _ sw.newSecond⟩
  have inX := (input_iff (g := grid s) rfl fresh _ _ _ _).mp
    ⟨X.link _ _ sw.first,X.link _ _ sw.second⟩
  have head : (if (expose fresh X.bits).1 then 1 else 0 : ℕ) =
      (if (expose fresh Y.bits).1 then 1 else 0 : ℕ) := by
    rw [← BandKernel.booked_at,← BandKernel.booked_at,h.names.fixed fix]
  have size : (grid s).rowSize c W.bits = (grid s).rowSize c T := by
    have e := inX.2.2.2
    rw [h.path,head,old.tail] at e
    exact Nat.add_left_cancel (e.symm.trans facts.2.2.2)
  have margin := facts.1
  rw [← h.path,old.rest k (by omega),old.rest (k+2) (by omega)] at margin
  have links := (output_iff (g := grid s) (c := c) rfl T (W.shape k)
    (W.shape (k+1)) (W.shape (k+2))).mpr ⟨margin,news.2.1,news.2.2.1,
      news.2.2.2.trans (congrArg ((W.shape (k+2)).card + ·) size)⟩
  have labels := h.names.tail fresh fix
  rw [old.tail] at labels
  exact ⟨out.fill sw.newFirst sw.newSecond links,rfl,labels⟩

theorem expand (s : Orientation) (av : Ready n n a (c::cs)) (adj : Adjacent n c a b)
    (v : (grid s).Cut a (c::cs) → ℂ) (w : (grid s).Cut b cs) :
    (splits (signs s n) av adj).layer v w =
      ∑ x : (grid s).Cut a (c::cs), (splits (signs s n) av adj).layer (Pi.single x 1) w * v x := by
  have e : ∑ x, v x • (Pi.single x 1 : (grid s).Cut a (c::cs) → ℂ) = v := by
    ext i
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [← e,map_sum,Finset.sum_apply]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul,mul_comm]

theorem predecessor (s : Orientation) (av : Ready n n a (c::cs)) (adj : Adjacent n c a b)
    (w : (grid s).Cut b cs) :
    ∃ x : (grid s).Cut a (c::cs), BandKernel.Step av.fresh.2.2 (vertex n c - 1) x w := by
  let z := splits (signs s n) av adj
  have nz : z.layer (z.back (Pi.single w 1)) w ≠ 0 := by
    rw [z.right_inverse,Pi.single_eq_same]
    exact one_ne_zero
  rw [expand s av adj] at nz
  obtain ⟨x,_,hx⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  refine ⟨x,BandKernel.kernel_ne av.fresh.2.2 (Nat.sub_add_cancel adj.positions.1) ?_⟩
  rw [← BandKernel.arbitrary_entry (av.swapAt adj)
    (signs s n _ av.fresh.1 _ av.fresh.2.1) av.fresh.2.2 (Nat.sub_add_cancel adj.positions.1)]
  exact left_ne_zero_of_mul hx

end Named

namespace Slots
variable (A : Slots n k) (s : Orientation) (g : GroupN k)

def Waiting (a : Frontier) (cs : List Cell) : Prop :=
  ∀ av : Ready n n a cs, ∃ e : Equiv.Perm ((grid s).Cut a cs),
    (∀ x, Named (A.perm g) x (e x)) ∧
    ∀ v x, A.carrier .columns s av g v (e x) = v x

theorem waiting_step (av : Ready n n a (c::cs)) (adj : Adjacent n c a b)
    (fix : image (A.perm g) c.2 = c.2) (before : A.Waiting s g a (c::cs)) :
    A.Waiting s g b cs := by
  intro _
  obtain ⟨e,he,hact⟩ := before av
  have exists_new (w : (grid s).Cut b cs) : ∃ z, Named (A.perm g) w z := by
    obtain ⟨x,hx⟩ := Named.predecessor s av adj w
    exact Named.lift (av.swapAt adj) (he x) fix hx
  obtain ⟨f,hf⟩ := Named.equiv exists_new
  refine ⟨f,hf,?_⟩
  intro v w
  let z := splits (signs s n) av adj
  have ev : z.layer (z.back v) = v := z.right_inverse _
  conv_lhs => rw [← ev]
  rw [A.natural .columns s av adj]
  conv_rhs => rw [← ev]
  rw [Named.expand,Named.expand,← Equiv.sum_comp e]
  apply Finset.sum_congr rfl
  intro x _
  rw [hact,Named.entry av adj (he x) (hf w) fix]

end Slots
end Fourier.RectangleSchedule.UnitGrid
